"""
Ghost gradients: bring back the features that no token uses.

A feature whose activation is always 0 gets no gradient. The ghost term lets the dead
features alone, with exp in place of ReLU, rebuild what the others missed:

    ghost = exp(x @ W_enc[:, dead] + b_enc[dead]) @ W_dec[dead]
    loss  = mse(ghost, x - x_recon)

The ghost output is scaled to half the length of the residual, and the loss to the size
of the reconstruction loss. Both scales, and the residual, are constants for the gradient.

Reference: Jermyn and Templeton, "Ghost Grads", Circuits Updates, January 2024
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from typing import Optional, Tuple


@triton.jit
def _ghost_grads_kernel(
    # Inputs
    residual_ptr,           # [batch, d_model]
    W_enc_ptr,              # [d_model, n_features]
    dead_indices_ptr,       # [n_dead] - indices of dead features
    # Output
    ghost_grads_ptr,        # [batch, n_dead] - gradients for dead features
    # Shapes
    batch_size,
    d_model,
    n_dead,
    n_features,
    # Strides
    stride_res_b, stride_res_d,
    stride_W_d, stride_W_f,
    stride_out_b, stride_out_d,
    # Blocks
    BLOCK_B: tl.constexpr,      # Batch tile
    BLOCK_D: tl.constexpr,      # d_model tile (reduction dim)
    BLOCK_DEAD: tl.constexpr,   # Dead features tile
):
    """
    Masked Sparse Matmul for Ghost Gradients.
    
    Computes: ghost_grads = residual @ W_enc[:, dead_indices]
    
    Key optimization: Only loads W_enc columns corresponding to dead features,
    reducing memory bandwidth by factor of n_features / n_dead.
    
    Each program computes a [BLOCK_B, BLOCK_DEAD] tile of the output.
    """
    pid_b = tl.program_id(0)  # Batch block
    pid_dead = tl.program_id(1)  # Dead feature block
    
    # Batch offsets
    b_start = pid_b * BLOCK_B
    b_offs = b_start + tl.arange(0, BLOCK_B)
    b_mask = b_offs < batch_size
    
    # Dead feature offsets
    dead_start = pid_dead * BLOCK_DEAD
    dead_offs = dead_start + tl.arange(0, BLOCK_DEAD)
    dead_mask = dead_offs < n_dead
    
    # Load dead indices (which columns of W_enc to access)
    dead_feat_indices = tl.load(
        dead_indices_ptr + dead_offs,
        mask=dead_mask,
        other=0
    )
    
    # Accumulator: [BLOCK_B, BLOCK_DEAD]
    acc = tl.zeros([BLOCK_B, BLOCK_DEAD], dtype=tl.float32)
    
    # Tiled dot product over d_model dimension
    for d_start in range(0, d_model, BLOCK_D):
        d_offs = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_model
        
        # Load residual tile: [BLOCK_B, BLOCK_D]
        res_tile = tl.load(
            residual_ptr + b_offs[:, None] * stride_res_b + d_offs[None, :] * stride_res_d,
            mask=b_mask[:, None] & d_mask[None, :],
            other=0.0
        )
        
        # Load W_enc columns for dead features: [BLOCK_D, BLOCK_DEAD]
        # W_enc is [d_model, n_features], we want W_enc[d_offs, dead_feat_indices]
        W_tile = tl.load(
            W_enc_ptr + d_offs[:, None] * stride_W_d + dead_feat_indices[None, :] * stride_W_f,
            mask=d_mask[:, None] & dead_mask[None, :],
            other=0.0
        )
        
        # Accumulate: [BLOCK_B, BLOCK_DEAD] += [BLOCK_B, BLOCK_D] @ [BLOCK_D, BLOCK_DEAD]
        acc += tl.dot(res_tile, W_tile)
    
    # Store output
    tl.store(
        ghost_grads_ptr + b_offs[:, None] * stride_out_b + dead_offs[None, :] * stride_out_d,
        acc,
        mask=b_mask[:, None] & dead_mask[None, :]
    )


def compute_ghost_grads(
    residual: torch.Tensor,
    W_enc: torch.Tensor,
    dead_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Multiply the residual by the encoder columns of the dead features only.

    It says how much each dead feature points towards the error. The loss below does
    not use it, and no gradient passes through the kernel.

    Args:
        residual: Reconstruction residual [batch, d_model]
        W_enc: Encoder weights [d_model, n_features]
        dead_mask: Boolean mask of dead features [n_features]

    Returns:
        products: residual @ W_enc[:, dead_indices] [batch, n_dead]
        dead_indices: Indices of dead features [n_dead]
    """
    assert residual.dim() == 2
    assert W_enc.dim() == 2
    assert dead_mask.dim() == 1
    assert residual.shape[1] == W_enc.shape[0]
    assert dead_mask.shape[0] == W_enc.shape[1]
    
    batch_size, d_model = residual.shape
    n_features = W_enc.shape[1]
    
    # Get dead feature indices
    dead_indices = torch.nonzero(dead_mask, as_tuple=True)[0].contiguous()
    n_dead = dead_indices.shape[0]
    
    if n_dead == 0:
        # No dead features - return empty tensors
        return (
            torch.empty(batch_size, 0, device=residual.device, dtype=residual.dtype),
            dead_indices,
        )
    
    # For small n_dead or CPU, use PyTorch
    if n_dead < 32 or not residual.is_cuda:
        return residual @ W_enc[:, dead_indices], dead_indices

    # Triton kernel
    ghost_grads = torch.empty(batch_size, n_dead, device=residual.device, dtype=residual.dtype)
    
    # Kernel config
    BLOCK_B = min(32, triton.next_power_of_2(batch_size))
    BLOCK_D = 64  # Tile for d_model
    BLOCK_DEAD = min(64, triton.next_power_of_2(n_dead))
    
    grid = (triton.cdiv(batch_size, BLOCK_B), triton.cdiv(n_dead, BLOCK_DEAD))
    
    _ghost_grads_kernel[grid](
        residual.contiguous(),
        W_enc.contiguous(),
        dead_indices.to(torch.int32),
        ghost_grads,
        batch_size, d_model, n_dead, n_features,
        residual.stride(0), residual.stride(1),
        W_enc.stride(0), W_enc.stride(1),
        ghost_grads.stride(0), ghost_grads.stride(1),
        BLOCK_B=BLOCK_B,
        BLOCK_D=BLOCK_D,
        BLOCK_DEAD=BLOCK_DEAD,
    )
    
    return ghost_grads, dead_indices


def compute_ghost_loss(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    W_dec: torch.Tensor,
    dead_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Loss of the dead features as if they had to rebuild the residual.

    Args:
        x: Input [batch, d_model]
        x_recon: Reconstruction [batch, d_model]
        W_enc: Encoder weights [d_model, n_features]
        b_enc: Encoder bias [n_features]
        W_dec: Decoder weights [n_features, d_model]
        dead_mask: Boolean mask of dead features [n_features]

    Returns:
        A scalar as large as the reconstruction loss. Its gradient reaches only the
        weights of the dead features
    """
    dead = torch.nonzero(dead_mask, as_tuple=True)[0]
    if dead.numel() == 0:
        return x.new_zeros(())

    # exp overflows early in 16 bits
    x = x.detach().float()
    residual = x - x_recon.detach().float()
    pre_act = x @ W_enc[:, dead].float() + b_enc[dead].float()
    # A constant for each sample goes away in the scale below, and keeps exp finite
    pre_act = pre_act - pre_act.detach().max(dim=-1, keepdim=True).values
    ghost = torch.exp(pre_act) @ W_dec[dead].float()

    eps = 1e-8
    scale = residual.norm(dim=-1, keepdim=True) / (2 * ghost.detach().norm(dim=-1, keepdim=True) + eps)
    loss = F.mse_loss(ghost * scale, residual)
    return loss * (residual.pow(2).mean() / (loss.detach() + eps))


class DeadLatentTracker:
    """
    Tracks feature activation counts for dead neuron detection.
    
    A feature is dead when the moving average of its uses in a batch is below a
    threshold. `window_size` is the number of batches the average looks back on.

    Example:
        >>> tracker = DeadLatentTracker(n_features=65536, window_size=1000)
        >>> for batch_idx, (values, indices) in enumerate(training_loop):
        ...     tracker.update(indices)
        ...     if batch_idx % 100 == 0:
        ...         dead_mask = tracker.get_dead_mask(threshold=0.01)
        ...         # Use dead_mask for ghost gradient computation
    """
    
    def __init__(
        self,
        n_features: int,
        window_size: int = 1000,
        decay: Optional[float] = None,
        device: str = "cuda",
    ):
        self.n_features = n_features
        self.window_size = window_size
        self.decay = 1 - 1 / window_size if decay is None else decay
        self.device = device
        
        # Activation counts (EMA)
        self.activation_ema = torch.zeros(n_features, device=device)
        self.update_count = 0
    
    def update(self, indices: torch.Tensor) -> None:
        """
        Update activation counts with new batch of active indices.
        
        Args:
            indices: Active feature indices [batch, k]
        """
        # Flatten indices and count unique
        flat_indices = indices.reshape(-1)
        activation_counts = torch.bincount(
            flat_indices.to(torch.int64),
            minlength=self.n_features
        ).float()
        
        # Update EMA
        self.activation_ema = (
            self.decay * self.activation_ema +
            (1 - self.decay) * activation_counts
        )
        self.update_count += 1
    
    def get_dead_mask(
        self,
        threshold: float = 0.01,
        min_updates: int = 100,
    ) -> torch.Tensor:
        """
        Get boolean mask of dead features.
        
        Args:
            threshold: EMA threshold below which feature is dead
            min_updates: Minimum updates before declaring features dead
            
        Returns:
            Boolean mask [n_features] where True = dead
        """
        if self.update_count < min_updates:
            # Not enough data - no features are dead yet
            return torch.zeros(self.n_features, dtype=torch.bool, device=self.device)
        
        return self.activation_ema < threshold
    
    def get_dead_count(self, threshold: float = 0.01) -> int:
        """Get number of dead features."""
        return self.get_dead_mask(threshold).sum().item()
    
    def reset(self) -> None:
        """Reset activation counts."""
        self.activation_ema.zero_()
        self.update_count = 0
