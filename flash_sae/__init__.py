"""Flash-SAE: High-performance Triton kernels for Sparse Autoencoders."""

from flash_sae.sae import FlashSAE, FlashSAEConfig, FlashSAETrainer
from flash_sae.kernels import (
    fused_encoder_forward,
    fused_decoder_forward,
    fused_topk,
    compute_ghost_grads,
    compute_ghost_loss,
    DeadLatentTracker,
)

__version__ = "0.1.0"
__all__ = [
    "FlashSAE",
    "FlashSAEConfig",
    "FlashSAETrainer",
    "fused_encoder_forward",
    "fused_decoder_forward",
    "fused_topk",
    "compute_ghost_grads",
    "compute_ghost_loss",
    "DeadLatentTracker",
]
