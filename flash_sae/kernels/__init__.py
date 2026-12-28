"""Triton kernels for Flash-SAE.

Module overview:
    - encoder: PyTorch matmul and top-k, with a sparse backward pass
    - decoder: Sparse decoder (reads only k rows per sample)
    - ghost_grads: Dead latent recovery
    - fp8_weights: FP8 weight quantization (decoded in PyTorch)
"""

from flash_sae.kernels.encoder import (
    fused_encoder_forward,
    fused_encoder_backward,
    fused_encoder_autograd,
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
)
from flash_sae.kernels.fp8_weights import (
    check_fp8_support,
    quantize_to_fp8,
    dequantize_from_fp8,
    fused_decoder_forward_fp8,
    fused_decoder_autograd_fp8,
    FP8WeightManager,
    FP8SAEMixin,
    convert_sae_to_fp8,
    estimate_fp8_speedup,
)

__all__ = [
    # Encoder
    "fused_encoder_forward",
    "fused_encoder_backward",
    "fused_encoder_autograd",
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
    # FP8
    "check_fp8_support",
    "quantize_to_fp8",
    "dequantize_from_fp8",
    "fused_decoder_forward_fp8",
    "fused_decoder_autograd_fp8",
    "FP8WeightManager",
    "FP8SAEMixin",
    "convert_sae_to_fp8",
    "estimate_fp8_speedup",
]
