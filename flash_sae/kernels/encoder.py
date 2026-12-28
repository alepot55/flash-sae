"""
Encoder for the SAE: matmul + activation + top-k.

There is no Triton kernel here. All n_features values have to be computed to find
the k largest, and the matrix product of PyTorch (cuBLAS) already does that well.
What this file adds is the backward pass, which touches only the active features.
"""

import torch
from typing import Optional, Tuple


def fused_encoder_forward(
    x: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    k: int,
    activation: str = "relu",
    jump_threshold: float = 0.0,
    return_pre_topk: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Encoder forward pass: the k largest activations of each sample.

    Args:
        x: Input activations [batch, d_model]
        W_enc: Encoder weights [d_model, n_features]
        b_enc: Encoder bias [n_features]
        k: Number of top features to select
        activation: "relu" or "jumprelu"
        jump_threshold: Threshold for JumpReLU
        return_pre_topk: Return full pre-topk activations
        
    Returns:
        values: Top-k activation values [batch, k]
        indices: Top-k feature indices [batch, k]
        pre_topk: (optional) Full activations [batch, n_features]
    """
    assert x.dim() == 2
    assert W_enc.dim() == 2
    assert x.shape[1] == W_enc.shape[0]
    
    pre_act = torch.addmm(b_enc, x, W_enc)
    
    if activation == "relu":
        pre_topk = torch.relu(pre_act)
    else:  # jumprelu
        pre_topk = torch.where(pre_act > jump_threshold, pre_act, 
                                torch.zeros_like(pre_act))
    
    # TopK selection
    values, indices = torch.topk(pre_topk, k, dim=-1, sorted=False)
    
    if not return_pre_topk:
        pre_topk_out = None
    else:
        pre_topk_out = pre_topk
    
    return values, indices, pre_topk_out


def fused_encoder_backward(
    grad_values: torch.Tensor,
    indices: torch.Tensor,
    x: torch.Tensor,
    W_enc: torch.Tensor,
    pre_topk: Optional[torch.Tensor] = None,
    grad_pre_topk: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Backward pass for fused encoder.
    
    Computes gradients for x, W_enc, and b_enc.
    Uses sparse computation since only k features are active per sample.
    
    Args:
        grad_values: Gradient w.r.t. top-k values [batch, k]
        indices: Top-k indices from forward [batch, k]
        x: Input from forward [batch, d_model]
        W_enc: Encoder weights [d_model, n_features]
        pre_topk: Activations before the selection [batch, n_features]. Where they
            are 0 the activation function let nothing through, and no gradient
        grad_pre_topk: Gradient w.r.t. pre_topk, such as the one of an L1 penalty
        
    Returns:
        grad_x: Gradient w.r.t. input [batch, d_model]
        grad_W_enc: Gradient w.r.t. weights [d_model, n_features]
        grad_b_enc: Gradient w.r.t. bias [n_features]
    """
    batch_size = grad_values.shape[0]
    n_features = W_enc.shape[1]
    
    # Scatter gradients to full feature space
    grad_acts = torch.zeros(
        batch_size, n_features,
        device=grad_values.device, dtype=grad_values.dtype
    )
    grad_acts.scatter_(1, indices, grad_values)
    if grad_pre_topk is not None:
        grad_acts += grad_pre_topk
    if pre_topk is not None:
        grad_acts *= pre_topk != 0
    
    # grad_b_enc = sum over batch
    grad_b_enc = grad_acts.sum(dim=0)
    
    # grad_W_enc = x^T @ grad_acts
    grad_W_enc = x.T @ grad_acts
    
    # grad_x = grad_acts @ W_enc^T
    grad_x = grad_acts @ W_enc.T
    
    return grad_x, grad_W_enc, grad_b_enc


class FusedEncoderFunction(torch.autograd.Function):
    """Autograd wrapper for fused encoder supporting backward pass."""
    
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        k: int,
        activation: str,
        jump_threshold: float,
        return_pre_topk: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass - calls fused encoder and saves tensors for backward."""
        # Call the underlying forward function
        values, indices, pre_topk = fused_encoder_forward(
            x, W_enc, b_enc, k, activation, jump_threshold, 
            return_pre_topk=True,  # Always compute for backward
        )
        
        # Save for backward
        ctx.mark_non_differentiable(indices)
        ctx.save_for_backward(x, W_enc, indices, pre_topk)
        ctx.return_pre_topk = return_pre_topk
        
        # Return pre_topk only if requested
        if return_pre_topk:
            return values, indices, pre_topk
        else:
            return values, indices, x.new_empty(0)
    
    @staticmethod
    def backward(ctx, grad_values, grad_indices, grad_pre_topk):
        """Backward pass - computes gradients for x, W_enc, b_enc."""
        x, W_enc, indices, pre_topk = ctx.saved_tensors
        
        grad_x, grad_W_enc, grad_b_enc = fused_encoder_backward(
            grad_values, indices, x, W_enc, pre_topk,
            grad_pre_topk if ctx.return_pre_topk else None,
        )
        
        # Return gradients for: x, W_enc, b_enc, k, activation, jump_threshold,
        #                       return_pre_topk
        return grad_x, grad_W_enc, grad_b_enc, None, None, None, None


def fused_encoder_autograd(
    x: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    k: int,
    activation: str = "relu",
    jump_threshold: float = 0.0,
    return_pre_topk: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Fused encoder with full autograd support for training.
    
    This is the main entry point for training.
    
    Args:
        x: Input activations [batch, d_model]
        W_enc: Encoder weights [d_model, n_features]
        b_enc: Encoder bias [n_features]
        k: Number of top features to select
        activation: "relu" or "jumprelu"
        jump_threshold: Threshold for JumpReLU
        return_pre_topk: Return full pre-topk activations
        
    Returns:
        values: Top-k activation values [batch, k]
        indices: Top-k feature indices [batch, k]
        pre_topk: (optional) Full activations [batch, n_features]
    """
    result = FusedEncoderFunction.apply(
        x, W_enc, b_enc, k, activation, jump_threshold,
        return_pre_topk
    )
    
    values, indices, pre_topk = result
    if not return_pre_topk:
        pre_topk = None
    
    return values, indices, pre_topk
