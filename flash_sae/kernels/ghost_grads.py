"""
Ghost Gradients: Dead Latent Recovery for SAEs.

Implements efficient gradient computation for "dead" neurons (features that
haven't fired in a while) to pull them back towards the data distribution.

Mathematical formulation:
    ghost_grad[j] = residual @ W_enc[:, j]  for j in dead_indices
    
Where:
    - residual = x - x_recon  [batch, d_model]
    - W_enc [d_model, n_features]
    - dead_indices: set of feature indices with activation count = 0

The Problem:
    Naive: residual @ W_enc followed by masking -> O(batch * d_model * n_features)
    
The Solution:
    Masked Sparse Matmul: Load only W_enc columns for dead features -> O(batch * d_model * n_dead)
    
For typical training: n_dead << n_features (1-5%), giving 20-100x speedup.

Reference: "Scaling Monosemanticity" (Anthropic, 2024) - Appendix on dead neuron recovery
"""

import torch
import triton
import triton.language as tl
from typing import Tuple, Optional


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


@triton.jit
def _ghost_grads_weight_kernel(
    # Inputs
    residual_ptr,           # [batch, d_model]
    ghost_grads_ptr,        # [batch, n_dead] - gradients from forward
    dead_indices_ptr,       # [n_dead]
    # Output
    grad_W_enc_ptr,         # [d_model, n_features] - accumulated sparse grads
    # Shapes
    batch_size,
    d_model,
    n_dead,
    n_features,
    # Strides
    stride_res_b, stride_res_d,
    stride_ghost_b, stride_ghost_d,
    stride_W_d, stride_W_f,
    # Blocks
    BLOCK_D: tl.constexpr,
    BLOCK_DEAD: tl.constexpr,
):
    """
    Backward kernel: Accumulate gradients for W_enc at dead indices.
    
    Computes: grad_W_enc[:, dead_indices] += residual.T @ ghost_grads
    
    This is the outer product of residual (d_model dimension) and ghost_grads.
    """
    pid_d = tl.program_id(0)
    pid_dead = tl.program_id(1)
    
    d_start = pid_d * BLOCK_D
    d_offs = d_start + tl.arange(0, BLOCK_D)
    d_mask = d_offs < d_model
    
    dead_start = pid_dead * BLOCK_DEAD
    dead_offs = dead_start + tl.arange(0, BLOCK_DEAD)
    dead_mask = dead_offs < n_dead
    
    # Load dead indices
    dead_feat_indices = tl.load(
        dead_indices_ptr + dead_offs,
        mask=dead_mask,
        other=0
    )
    
    # Accumulator: [BLOCK_D, BLOCK_DEAD]
    acc = tl.zeros([BLOCK_D, BLOCK_DEAD], dtype=tl.float32)
    
    # Accumulate over batch
    for b in range(batch_size):
        # Load residual[b, d_offs]
        res = tl.load(
            residual_ptr + b * stride_res_b + d_offs * stride_res_d,
            mask=d_mask,
            other=0.0
        )
        
        # Load ghost_grads[b, dead_offs]
        grad = tl.load(
            ghost_grads_ptr + b * stride_ghost_b + dead_offs * stride_ghost_d,
            mask=dead_mask,
            other=0.0
        )
        
        # Outer product: [BLOCK_D] x [BLOCK_DEAD] -> [BLOCK_D, BLOCK_DEAD]
        acc += res[:, None] * grad[None, :]
    
    # Atomic add to grad_W_enc (since multiple batches accumulate)
    for i in range(BLOCK_D):
        for j in range(BLOCK_DEAD):
            d_idx = d_start + i
            dead_local = dead_start + j
            if d_idx < d_model and dead_local < n_dead:
                feat_idx = tl.load(dead_indices_ptr + dead_local)
                val = tl.sum(tl.where(
                    (tl.arange(0, BLOCK_D) == i)[:, None] & (tl.arange(0, BLOCK_DEAD) == j)[None, :],
                    acc,
                    0.0
                ))
                tl.atomic_add(grad_W_enc_ptr + d_idx * stride_W_d + feat_idx * stride_W_f, val)


def compute_ghost_grads(
    residual: torch.Tensor,
    W_enc: torch.Tensor,
    dead_mask: torch.Tensor,
    return_weight_grads: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute ghost gradients for dead latents.
    
    Ghost gradients allow dead neurons (features that never fire) to receive
    gradients that pull them towards the data distribution. This is crucial
    for preventing feature collapse in SAE training.
    
    Mathematical formulation:
        For each dead feature j:
            ghost_grad[j] = mean_batch(residual @ W_enc[:, j])
            
        The gradient update pulls W_enc[:, j] to point towards regions
        of high reconstruction error, encouraging the feature to activate.
    
    Args:
        residual: Reconstruction residual [batch, d_model]
        W_enc: Encoder weights [d_model, n_features]
        dead_mask: Boolean mask of dead features [n_features]
        return_weight_grads: Also compute gradients for W_enc[dead]
        
    Returns:
        ghost_grads: Gradients for dead features [batch, n_dead]
        dead_indices: Indices of dead features [n_dead]
        grad_W_enc: (optional) Weight gradients [d_model, n_features] (sparse)
        
    Performance:
        For n_features=65536, n_dead=1000 (1.5%):
        - Naive: 65536 * d_model * batch FLOPs
        - Sparse: 1000 * d_model * batch FLOPs (~65x speedup)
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
            None
        )
    
    # For small n_dead or CPU, use PyTorch
    if n_dead < 32 or not residual.is_cuda:
        ghost_grads = residual @ W_enc[:, dead_indices]
        
        if return_weight_grads:
            # grad_W_enc[:, dead_indices] = residual.T @ (some_activation_grad)
            # For ghost grads, we want to pull towards residual direction
            grad_W_enc = torch.zeros_like(W_enc)
            grad_W_enc[:, dead_indices] = residual.T @ torch.ones_like(ghost_grads)
            return ghost_grads, dead_indices, grad_W_enc
        
        return ghost_grads, dead_indices, None
    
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
    
    grad_W_enc = None
    if return_weight_grads:
        # Compute weight gradients for dead features
        # This is more expensive, so often done separately
        grad_W_enc = torch.zeros_like(W_enc)
        
        # For now, use PyTorch - the Triton kernel for this is complex
        # grad_W = residual.T @ ones_like(ghost_grads_scaled)
        # The "ghost gradient" weight update is: W_enc[:, dead] += lr * residual.mean(0, keepdim=True).T @ ghost_scale
        grad_W_enc[:, dead_indices] = residual.mean(dim=0, keepdim=True).T.expand(-1, n_dead)
    
    return ghost_grads, dead_indices, grad_W_enc


def compute_ghost_loss(
    ghost_grads: torch.Tensor,
    dead_indices: torch.Tensor,
    n_features: int,
    ghost_coef: float = 0.1,
) -> torch.Tensor:
    """
    Compute ghost gradient loss term.
    
    The ghost loss encourages dead features to activate by pushing their
    encoder directions towards high-error regions of the input distribution.
    
    Loss formulation:
        L_ghost = -ghost_coef * mean(|ghost_grads|)
        
    The negative sign means we're maximizing the alignment between dead
    feature directions and the reconstruction residual.
    
    Args:
        ghost_grads: Ghost gradients [batch, n_dead]
        dead_indices: Indices of dead features [n_dead]
        n_features: Total number of features
        ghost_coef: Coefficient for ghost loss
        
    Returns:
        Ghost loss (scalar tensor)
    """
    if ghost_grads.shape[1] == 0:
        return torch.tensor(0.0, device=ghost_grads.device)
    
    # L2 norm of ghost grads, normalized by number of dead features
    ghost_norm = torch.norm(ghost_grads, dim=0).mean()
    
    # Scale by ratio of dead features (so loss magnitude is stable)
    dead_ratio = ghost_grads.shape[1] / n_features
    
    return -ghost_coef * ghost_norm * dead_ratio


class DeadLatentTracker:
    """
    Tracks feature activation counts for dead neuron detection.
    
    A feature is considered "dead" if it hasn't activated in the last
    `window_size` batches. The tracker uses exponential moving average
    for smooth decay.
    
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
        decay: float = 0.999,
        device: str = "cuda",
    ):
        self.n_features = n_features
        self.window_size = window_size
        self.decay = decay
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


class GhostGradientMixin:
    """
    Mixin class adding ghost gradient support to SAE modules.
    
    Add this to FlashSAE via multiple inheritance or composition.
    """
    
    def init_ghost_tracking(
        self,
        window_size: int = 1000,
        ghost_coef: float = 0.1,
    ) -> None:
        """Initialize ghost gradient tracking."""
        self.dead_tracker = DeadLatentTracker(
            n_features=self.config.n_features,
            window_size=window_size,
            device=self.W_enc.device,
        )
        self.ghost_coef = ghost_coef
    
    def compute_ghost_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        indices: torch.Tensor,
        dead_threshold: float = 0.01,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute ghost gradient loss component.
        
        Should be called during training to maintain feature diversity.
        
        Args:
            x: Original input [batch, d_model]
            x_recon: Reconstruction [batch, d_model]
            indices: Active feature indices [batch, k]
            dead_threshold: Threshold for dead feature detection
            
        Returns:
            ghost_loss: Scalar loss tensor
            stats: Dict with ghost gradient statistics
        """
        # Update tracker
        self.dead_tracker.update(indices)
        
        # Get dead mask
        dead_mask = self.dead_tracker.get_dead_mask(dead_threshold)
        n_dead = dead_mask.sum().item()
        
        if n_dead == 0:
            return torch.tensor(0.0, device=x.device), {"n_dead": 0}
        
        # Compute residual
        residual = x - x_recon
        
        # Compute ghost grads
        ghost_grads, dead_indices, _ = compute_ghost_grads(
            residual, self.W_enc, dead_mask
        )
        
        # Compute loss
        loss = compute_ghost_loss(
            ghost_grads, dead_indices,
            self.config.n_features, self.ghost_coef
        )
        
        stats = {
            "n_dead": n_dead,
            "dead_ratio": n_dead / self.config.n_features,
            "ghost_grad_norm": ghost_grads.norm().item(),
        }
        
        return loss, stats
