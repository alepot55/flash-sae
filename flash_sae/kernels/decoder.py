"""
Fused Decoder kernel for SAE.

The decoder takes sparse activations (values + indices) and reconstructs
the original space. This is inherently sparse matmul + bias.

Memory analysis for d_model=4096, n_features=65536, k=64, batch=2048, bf16:
- Naive (densify + matmul): 2048*65536*2 + 2048*4096*2 = 285MB
- Fused sparse: 2048*64*2*2 + 2048*4096*2 = 17MB (read sparse, write dense)

The key optimization is computing x_recon = sum_i(act_i * W_dec[idx_i, :]) + b_dec
without materializing the full [batch, n_features] tensor.
"""

import torch
import triton
import triton.language as tl
from typing import Tuple


@triton.jit
def _decoder_forward_kernel(
    # Sparse input
    values_ptr,         # [batch, k]
    indices_ptr,        # [batch, k]
    # Weights
    W_dec_ptr,          # [n_features, d_model]
    b_dec_ptr,          # [d_model]
    # Output
    out_ptr,            # [batch, d_model]
    # Shapes
    batch_size,
    d_model,
    k: tl.constexpr,    # Must be constexpr for loop
    # Strides
    stride_val_b,
    stride_idx_b,
    stride_W_f, stride_W_d,
    stride_out_b,
    # Blocks
    BLOCK_D: tl.constexpr,
):
    """
    Sparse decoder: computes x_recon = sparse_acts @ W_dec + b_dec
    
    Each program handles one (batch, d_model_block) tile.
    Processes all k sparse activations and accumulates into output.
    """
    pid_batch = tl.program_id(0)
    pid_d = tl.program_id(1)
    
    if pid_batch >= batch_size:
        return
    
    # d_model slice for this program
    d_start = pid_d * BLOCK_D
    d_offs = d_start + tl.arange(0, BLOCK_D)
    d_mask = d_offs < d_model
    
    # Load bias and initialize accumulator
    acc = tl.load(b_dec_ptr + d_offs, mask=d_mask, other=0.0)
    
    # Pointers for this batch element
    vals_ptr = values_ptr + pid_batch * stride_val_b
    idxs_ptr = indices_ptr + pid_batch * stride_idx_b
    
    # Process all k sparse activations
    for ki in range(k):
        # Load sparse value and index
        val = tl.load(vals_ptr + ki)
        idx = tl.load(idxs_ptr + ki)
        
        # Gather W_dec row: W_dec[idx, d_start:d_start+BLOCK_D]
        W_row = tl.load(
            W_dec_ptr + idx * stride_W_f + d_offs * stride_W_d,
            mask=d_mask,
            other=0.0
        )
        
        # Accumulate: acc += val * W_row
        acc += val * W_row
    
    # Store output
    tl.store(
        out_ptr + pid_batch * stride_out_b + d_offs,
        acc,
        mask=d_mask
    )


def fused_decoder_forward(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
) -> torch.Tensor:
    """
    Fused sparse decoder forward.
    
    Computes: x_recon = sparse_acts @ W_dec + b_dec
    
    Args:
        values: Sparse activation values [batch, k]
        indices: Sparse activation indices [batch, k]
        W_dec: Decoder weights [n_features, d_model]
        b_dec: Decoder bias [d_model]
        
    Returns:
        x_recon: Reconstructed activations [batch, d_model]
        
    Performance:
        For d_model=4096, n_features=65536, k=64, batch=2048:
        - Memory read: 17MB (sparse acts + k rows of W_dec per sample)
        - Memory write: 17MB (dense output)
        - vs 285MB for naive dense approach
    """
    assert values.dim() == 2
    assert indices.dim() == 2
    assert values.shape == indices.shape
    
    batch_size, k = values.shape
    n_features, d_model = W_dec.shape
    
    # Ensure contiguous for correct strides
    values = values.contiguous()
    indices = indices.contiguous()
    W_dec = W_dec.contiguous()
    b_dec = b_dec.contiguous()
    
    # Convert indices to int32 for Triton
    indices_i32 = indices.to(torch.int32)
    
    # Allocate output
    x_recon = torch.empty(batch_size, d_model, device=values.device, dtype=values.dtype)
    
    # Kernel config - BLOCK_D should divide d_model well
    BLOCK_D = min(128, triton.next_power_of_2(d_model))
    
    grid = (batch_size, triton.cdiv(d_model, BLOCK_D))
    
    _decoder_forward_kernel[grid](
        values, indices_i32,
        W_dec, b_dec,
        x_recon,
        batch_size, d_model, k,
        values.stride(0),
        indices_i32.stride(0),
        W_dec.stride(0), W_dec.stride(1),
        x_recon.stride(0),
        BLOCK_D=BLOCK_D,
    )
    
    return x_recon


def fused_decoder_forward_pytorch(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch reference implementation for decoder.
    
    Uses index_select + einsum for efficient sparse computation.
    """
    batch_size, k = values.shape
    n_features, d_model = W_dec.shape
    
    # Gather the relevant rows of W_dec for each sample
    # indices: [batch, k] -> flat_indices: [batch * k]
    flat_indices = indices.reshape(-1)
    
    # W_gathered: [batch * k, d_model]
    W_gathered = W_dec[flat_indices]
    
    # Reshape: [batch, k, d_model]
    W_gathered = W_gathered.reshape(batch_size, k, d_model)
    
    # Compute: sum over k of values * W_gathered
    # values: [batch, k] -> [batch, k, 1]
    # W_gathered: [batch, k, d_model]
    # Result: [batch, d_model]
    x_recon = (values.unsqueeze(-1) * W_gathered).sum(dim=1) + b_dec
    
    return x_recon


def fused_decoder_backward(
    grad_output: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Backward pass for decoder.
    
    Args:
        grad_output: Gradient w.r.t. x_recon [batch, d_model]
        values: Sparse activation values [batch, k]
        indices: Sparse activation indices [batch, k]
        W_dec: Decoder weights [n_features, d_model]
        
    Returns:
        grad_values: Gradient w.r.t. sparse values [batch, k]
        grad_W_dec: Gradient w.r.t. decoder weights [n_features, d_model]
        grad_b_dec: Gradient w.r.t. decoder bias [d_model]
    """
    batch_size, d_model = grad_output.shape
    k = values.shape[1]
    n_features = W_dec.shape[0]
    
    # grad_b_dec = sum(grad_output, dim=0)
    grad_b_dec = grad_output.sum(dim=0)
    
    # grad_values[b, i] = grad_output[b] @ W_dec[indices[b, i]]
    # Vectorized: gather W_dec rows, then batch dot product
    flat_indices = indices.reshape(-1)
    W_gathered = W_dec[flat_indices].reshape(batch_size, k, d_model)
    
    # [batch, k] = sum([batch, 1, d_model] * [batch, k, d_model], dim=-1)
    grad_values = (grad_output.unsqueeze(1) * W_gathered).sum(dim=-1)
    
    # grad_W_dec: scatter-add values * grad_output to appropriate rows
    grad_W_dec = torch.zeros_like(W_dec)
    
    # For each sample, for each active feature
    for b in range(batch_size):
        for i in range(k):
            idx = indices[b, i].item()
            grad_W_dec[idx] += values[b, i] * grad_output[b]
    
    return grad_values, grad_W_dec, grad_b_dec


class FusedDecoderFunction(torch.autograd.Function):
    """Autograd wrapper for fused decoder."""
    
    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        indices: torch.Tensor,
        W_dec: torch.Tensor,
        b_dec: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(values, indices, W_dec)
        return fused_decoder_forward(values, indices, W_dec, b_dec)
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        values, indices, W_dec = ctx.saved_tensors
        grad_values, grad_W_dec, grad_b_dec = fused_decoder_backward(
            grad_output, values, indices, W_dec
        )
        return grad_values, None, grad_W_dec, grad_b_dec


def fused_decoder_autograd(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
) -> torch.Tensor:
    """Decoder with autograd support."""
    return FusedDecoderFunction.apply(values, indices, W_dec, b_dec)
