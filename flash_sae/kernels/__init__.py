"""Triton kernels for Flash-SAE.

Module overview:
    - topk: Fused TopK selection (with approximate/block-wise variants)
    - encoder: Fused encoder with JumpReLU O(N) sparse path
    - decoder: Sparse decoder (reads only k rows per sample)
    - ghost_grads: Dead latent recovery via masked sparse matmul
    - fp8_weights: FP8 weight quantization for H100/Hopper optimization
"""

from flash_sae.kernels.topk import fused_topk, fused_topk_backward
from flash_sae.kernels.encoder import (
    fused_encoder_forward,
    fused_encoder_backward,
    fused_encoder_autograd,
    fused_jumprelu_encoder_forward,
    FusedEncoderFunction,
)
from flash_sae.kernels.decoder import (
    fused_decoder_forward,
    fused_decoder_backward,
    fused_decoder_autograd,
    FusedDecoderFunction,
)
from flash_sae.kernels.ghost_grads import (
    compute_ghost_grads,
    compute_ghost_loss,
    DeadLatentTracker,
    GhostGradientMixin,
)
from flash_sae.kernels.fp8_weights import (
    check_fp8_support,
    quantize_to_fp8,
    dequantize_from_fp8,
    fused_decoder_forward_fp8,
    FP8WeightManager,
    FP8SAEMixin,
    convert_sae_to_fp8,
    estimate_fp8_speedup,
)

__all__ = [
    # TopK
    "fused_topk",
    "fused_topk_backward",
    # Encoder
    "fused_encoder_forward",
    "fused_encoder_backward",
    "fused_encoder_autograd",
    "fused_jumprelu_encoder_forward",
    "FusedEncoderFunction",
    # Decoder
    "fused_decoder_forward",
    "fused_decoder_backward",
    "fused_decoder_autograd",
    "FusedDecoderFunction",
    # Ghost Grads
    "compute_ghost_grads",
    "compute_ghost_loss",
    "DeadLatentTracker",
    "GhostGradientMixin",
    # FP8
    "check_fp8_support",
    "quantize_to_fp8",
    "dequantize_from_fp8",
    "fused_decoder_forward_fp8",
    "FP8WeightManager",
    "FP8SAEMixin",
    "convert_sae_to_fp8",
    "estimate_fp8_speedup",
]
