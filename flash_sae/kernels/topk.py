"""
Fused TopK kernel for sparse activations.

This kernel performs TopK selection in a single pass, avoiding multiple memory
round-trips that occur with torch.topk + scatter operations.
"""

import torch
import triton
import triton.language as tl
from typing import Tuple


@triton.jit
def _topk_forward_kernel(
    # Pointers
    input_ptr,          # [batch, n_features]
    values_ptr,         # [batch, k] - output top values
    indices_ptr,        # [batch, k] - output top indices
    # Shapes
    batch_size,
    n_features,
    k: tl.constexpr,
    # Strides
    stride_batch,
    # Block sizes
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused TopK kernel using parallel reduction.
    
    For each row in the batch, finds the top-k values and their indices.
    Uses a heap-based approach within each block for memory efficiency.
    """
    pid = tl.program_id(0)
    
    if pid >= batch_size:
        return
    
    # Initialize top-k storage in registers
    # We use a simple approach: scan all features and maintain top-k
    # For H100/A100, this is memory-bound so register pressure is acceptable
    
    # Load row pointer
    row_ptr = input_ptr + pid * stride_batch
    out_vals_ptr = values_ptr + pid * k
    out_idx_ptr = indices_ptr + pid * k
    
    # Initialize min-heap for top-k (store negated for max-heap behavior)
    # Using fixed arrays for k values
    top_vals = tl.full([k], float('-inf'), dtype=tl.float32)
    top_idxs = tl.full([k], 0, dtype=tl.int32)
    
    # Scan through all features in blocks
    for block_start in range(0, n_features, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_features
        
        # Load block of activations
        vals = tl.load(row_ptr + offsets, mask=mask, other=float('-inf'))
        
        # For each value, check if it should be in top-k
        # This is a simplified approach - production would use proper heap
        for i in range(BLOCK_SIZE):
            if block_start + i < n_features:
                val = tl.load(row_ptr + block_start + i)
                idx = block_start + i
                
                # Find minimum in current top-k
                min_val = top_vals[0]
                min_pos = 0
                for j in range(1, k):
                    if top_vals[j] < min_val:
                        min_val = top_vals[j]
                        min_pos = j
                
                # Replace if current value is larger
                if val > min_val:
                    top_vals = tl.where(
                        tl.arange(0, k) == min_pos,
                        val,
                        top_vals
                    )
                    top_idxs = tl.where(
                        tl.arange(0, k) == min_pos,
                        idx,
                        top_idxs
                    )
    
    # Store results
    for i in range(k):
        tl.store(out_vals_ptr + i, top_vals[i])
        tl.store(out_idx_ptr + i, top_idxs[i])


@triton.jit
def _topk_forward_kernel_v2(
    # Pointers
    input_ptr,          # [batch, n_features]
    values_ptr,         # [batch, k] - output top values  
    indices_ptr,        # [batch, k] - output top indices
    # Shapes
    batch_size,
    n_features,
    k,
    # Strides
    stride_input_batch,
    stride_output_batch,
    # Block sizes
    BLOCK_N: tl.constexpr,
    K_BLOCK: tl.constexpr,  # Must be >= k, power of 2
):
    """
    Optimized TopK using bitonic sort on blocks + merge.
    
    Strategy:
    1. Process n_features in BLOCK_N chunks
    2. Each chunk: find local top-k using parallel sort
    3. Merge local top-k with running top-k
    
    This is more memory-efficient than full sort for large n_features.
    """
    pid_batch = tl.program_id(0)
    
    if pid_batch >= batch_size:
        return
    
    # Pointers for this batch element
    input_row = input_ptr + pid_batch * stride_input_batch
    out_vals = values_ptr + pid_batch * stride_output_batch
    out_idxs = indices_ptr + pid_batch * stride_output_batch
    
    # Running top-k (initialized to -inf)
    running_vals = tl.full([K_BLOCK], float('-inf'), dtype=tl.float32)
    running_idxs = tl.zeros([K_BLOCK], dtype=tl.int32)
    
    # Process features in blocks
    for block_start in range(0, n_features, BLOCK_N):
        # Load block
        offsets = block_start + tl.arange(0, BLOCK_N)
        mask = offsets < n_features
        block_vals = tl.load(input_row + offsets, mask=mask, other=float('-inf'))
        block_idxs = offsets
        
        # Merge with running top-k
        # Concatenate: [running_vals, block_vals] then take top-k
        # For efficiency, we do pairwise comparison
        
        # Compare running with block (simplified parallel merge)
        for i in range(K_BLOCK):
            # Find max in block that's greater than running min
            block_max_val = tl.max(block_vals)
            block_max_idx = tl.argmax(block_vals, axis=0)
            
            running_min_val = tl.min(running_vals)
            running_min_idx = tl.argmin(running_vals, axis=0)
            
            if block_max_val > running_min_val:
                # Swap
                actual_idx = block_start + block_max_idx
                running_vals = tl.where(
                    tl.arange(0, K_BLOCK) == running_min_idx,
                    block_max_val,
                    running_vals
                )
                running_idxs = tl.where(
                    tl.arange(0, K_BLOCK) == running_min_idx,
                    actual_idx,
                    running_idxs
                )
                # Mark used
                block_vals = tl.where(
                    tl.arange(0, BLOCK_N) == block_max_idx,
                    float('-inf'),
                    block_vals
                )
            else:
                break
    
    # Write output (only first k elements)
    k_range = tl.arange(0, K_BLOCK)
    k_mask = k_range < k
    tl.store(out_vals + k_range, running_vals, mask=k_mask)
    tl.store(out_idxs + k_range, running_idxs, mask=k_mask)


def fused_topk(
    x: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused TopK selection for sparse activations.
    
    Args:
        x: Input tensor of shape [batch, n_features]
        k: Number of top elements to select
        
    Returns:
        values: Top-k values [batch, k]
        indices: Top-k indices [batch, k]
    
    Note:
        For H100/A100 with large feature dimensions (64K+), this fused kernel
        reduces memory traffic by avoiding intermediate tensors from torch.topk.
    """
    assert x.dim() == 2, f"Expected 2D tensor, got {x.dim()}D"
    batch_size, n_features = x.shape
    
    # For small k and large n_features, PyTorch topk is already optimized
    # Our kernel shines when we need to fuse with encoder/activation
    if n_features <= 4096:
        return torch.topk(x, k, dim=-1, sorted=False)
    
    # Allocate output
    values = torch.empty(batch_size, k, device=x.device, dtype=x.dtype)
    indices = torch.empty(batch_size, k, device=x.device, dtype=torch.int64)
    
    # Kernel config
    BLOCK_N = min(1024, triton.next_power_of_2(n_features))
    K_BLOCK = triton.next_power_of_2(k)
    
    # Launch kernel
    grid = (batch_size,)
    _topk_forward_kernel_v2[grid](
        x, values, indices,
        batch_size, n_features, k,
        x.stride(0), values.stride(0),
        BLOCK_N=BLOCK_N,
        K_BLOCK=K_BLOCK,
    )
    
    return values, indices


@triton.jit
def _topk_backward_kernel(
    # Grad output
    grad_values_ptr,    # [batch, k]
    indices_ptr,        # [batch, k]
    # Grad input
    grad_input_ptr,     # [batch, n_features]
    # Shapes
    batch_size,
    n_features,
    k,
    # Strides
    stride_grad_batch,
    stride_idx_batch,
    stride_out_batch,
    # Block
    BLOCK_K: tl.constexpr,
):
    """Scatter gradients back to original positions."""
    pid = tl.program_id(0)
    
    if pid >= batch_size:
        return
    
    grad_row = grad_values_ptr + pid * stride_grad_batch
    idx_row = indices_ptr + pid * stride_idx_batch
    out_row = grad_input_ptr + pid * stride_out_batch
    
    # Scatter gradients
    for i in range(0, k, BLOCK_K):
        offsets = i + tl.arange(0, BLOCK_K)
        mask = offsets < k
        
        grads = tl.load(grad_row + offsets, mask=mask, other=0.0)
        idxs = tl.load(idx_row + offsets, mask=mask, other=0)
        
        # Atomic add for safety (though indices should be unique)
        tl.atomic_add(out_row + idxs, grads, mask=mask)


def fused_topk_backward(
    grad_values: torch.Tensor,
    indices: torch.Tensor,
    n_features: int,
) -> torch.Tensor:
    """
    Backward pass for fused TopK.
    
    Args:
        grad_values: Gradient w.r.t. top-k values [batch, k]
        indices: Indices from forward pass [batch, k]
        n_features: Original number of features
        
    Returns:
        grad_input: Gradient w.r.t. input [batch, n_features]
    """
    batch_size, k = grad_values.shape
    
    # Allocate output (zeros)
    grad_input = torch.zeros(
        batch_size, n_features,
        device=grad_values.device,
        dtype=grad_values.dtype
    )
    
    BLOCK_K = min(64, triton.next_power_of_2(k))
    grid = (batch_size,)
    
    _topk_backward_kernel[grid](
        grad_values, indices, grad_input,
        batch_size, n_features, k,
        grad_values.stride(0), indices.stride(0), grad_input.stride(0),
        BLOCK_K=BLOCK_K,
    )
    
    return grad_input


class FusedTopKFunction(torch.autograd.Function):
    """Autograd wrapper for fused TopK."""
    
    @staticmethod
    def forward(ctx, x: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        values, indices = fused_topk(x, k)
        ctx.save_for_backward(indices)
        ctx.n_features = x.shape[-1]
        return values, indices
    
    @staticmethod
    def backward(ctx, grad_values: torch.Tensor, grad_indices: torch.Tensor):
        indices, = ctx.saved_tensors
        grad_input = fused_topk_backward(grad_values, indices, ctx.n_features)
        return grad_input, None


def fused_topk_autograd(x: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """TopK with autograd support."""
    return FusedTopKFunction.apply(x, k)
