"""
Flash-SAE: High-performance Sparse Autoencoder module.

This module implements the Top-K SAE architecture from "Scaling Monosemanticity"
with Triton-optimized kernels for H100/A100 GPUs.

Architecture:
    encoder: x -> topk(activation(x @ W_enc + b_enc), k)
    decoder: sparse_acts @ W_dec + b_dec

Key optimizations:
    1. Fused encoder kernel: matmul + activation + O(N) JumpReLU sparse path
    2. Sparse decoder: only reads k rows of W_dec per sample
    3. Ghost gradients: Dead latent recovery via masked sparse matmul
    4. FP8 weights: Half memory bandwidth on H100/Hopper (optional)
    5. Memory-efficient gradients: sparse backward passes

Performance targets (d=4096, n=65536, k=64, batch=2048):
    - Encoder: 2-3x speedup via JumpReLU O(N) path
    - Decoder: 10-15x speedup via sparse kernel
    - FP8: Additional 1.5-2x on Hopper architecture
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Literal, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_sae.kernels.encoder import (
    fused_encoder_forward,
    fused_encoder_backward,
    fused_encoder_autograd,
)
from flash_sae.kernels.decoder import (
    fused_decoder_forward,
    fused_decoder_backward,
    fused_decoder_autograd,
)
from flash_sae.kernels.ghost_grads import (
    compute_ghost_grads,
    compute_ghost_loss,
    DeadLatentTracker,
)
from flash_sae.kernels.fp8_weights import (
    check_fp8_support,
    fused_decoder_forward_fp8,
    FP8WeightManager,
    FP8QuantConfig,
)


@dataclass
class FlashSAEConfig:
    """Configuration for Flash-SAE."""
    
    # Architecture
    d_model: int = 4096
    """Dimension of input activations (e.g., residual stream)."""
    
    n_features: int = 65536
    """Number of dictionary features (typically 8-16x d_model)."""
    
    k: int = 64
    """Number of top-k features to select (sparsity level)."""
    
    # Activation
    activation: Literal["relu", "jumprelu"] = "jumprelu"
    """Activation function: 'relu' or 'jumprelu' (recommended for SOTA)."""
    
    jump_threshold: float = 0.0
    """Threshold for JumpReLU activation. Set via training or calibration."""
    
    use_fused_jumprelu: bool = True
    """Use O(N) fused JumpReLU path (vs O(N log k) TopK)."""
    
    # Initialization
    dec_init_norm: float = 0.08
    """Initial norm for decoder columns (features)."""
    
    # Training
    l1_coef: float = 0.0
    """L1 sparsity penalty coefficient (on pre-topk activations)."""
    
    normalize_decoder: bool = True
    """Whether to normalize decoder columns to unit norm after each step."""
    
    # Ghost Gradients (Dead Latent Recovery)
    use_ghost_grads: bool = True
    """Enable ghost gradient computation for dead latent recovery."""
    
    ghost_coef: float = 0.1
    """Coefficient for ghost gradient loss term."""
    
    dead_threshold: float = 0.01
    """EMA threshold below which a feature is considered dead."""
    
    ghost_window_size: int = 1000
    """Window size (batches) for dead latent tracking."""
    
    # FP8 Quantization (H100/Hopper optimization)
    use_fp8: bool = False
    """Enable FP8 weight quantization for decoder (2x bandwidth reduction)."""
    
    fp8_config: Optional[FP8QuantConfig] = None
    """FP8 quantization configuration."""
    
    # Precision
    dtype: torch.dtype = torch.bfloat16
    """Data type for weights and computation."""
    
    # Performance
    use_triton: bool = True
    """Use Triton kernels (disable for debugging/CPU)."""


class FlashSAE(nn.Module):
    """
    Flash-SAE: Memory-optimized Sparse Autoencoder.
    
    Implements Top-K SAE with fused Triton kernels for efficient training
    and inference on H100/A100 GPUs.
    
    Features:
        1. O(N) JumpReLU encoder (no sorting needed)
        2. Sparse decoder (only reads k rows of W_dec)
        3. Ghost gradients for dead latent recovery
        4. FP8 weight support for 2x bandwidth reduction
    
    Example:
        >>> config = FlashSAEConfig(d_model=4096, n_features=65536, k=64)
        >>> sae = FlashSAE(config).cuda()
        >>> x = torch.randn(2048, 4096, device='cuda', dtype=torch.bfloat16)
        >>> x_recon, aux_data = sae(x)
        >>> loss = sae.compute_loss(x, x_recon, aux_data)
    
    Memory Usage (d=4096, f=65536, k=64, batch=2048, bf16):
        Weights: ~1GB (W_enc + W_dec + biases)
        Forward: ~17MB intermediate (vs ~600MB for naive)
        Backward: ~34MB gradient buffers (sparse)
    """
    
    def __init__(self, config: FlashSAEConfig):
        super().__init__()
        self.config = config
        
        # Encoder: [d_model, n_features]
        self.W_enc = nn.Parameter(torch.empty(
            config.d_model, config.n_features, dtype=config.dtype
        ))
        self.b_enc = nn.Parameter(torch.zeros(
            config.n_features, dtype=config.dtype
        ))
        
        # Decoder: [n_features, d_model]
        self.W_dec = nn.Parameter(torch.empty(
            config.n_features, config.d_model, dtype=config.dtype
        ))
        self.b_dec = nn.Parameter(torch.zeros(
            config.d_model, dtype=config.dtype
        ))
        
        self._init_weights()
        self._init_ghost_grads()
        self._init_fp8()
    
    def _init_weights(self):
        """Initialize weights following best practices from SAE literature."""
        # Encoder: Kaiming uniform for ReLU
        nn.init.kaiming_uniform_(self.W_enc, a=0, mode='fan_in', nonlinearity='relu')
        
        # Decoder: Initialize columns with target norm
        nn.init.normal_(self.W_dec, std=self.config.dec_init_norm)
        if self.config.normalize_decoder:
            with torch.no_grad():
                self.W_dec.data = F.normalize(self.W_dec.data, dim=1)
    
    def _init_ghost_grads(self):
        """Initialize ghost gradient tracking for dead latent recovery."""
        self.dead_tracker: Optional[DeadLatentTracker] = None
        if self.config.use_ghost_grads:
            self.dead_tracker = DeadLatentTracker(
                n_features=self.config.n_features,
                window_size=self.config.ghost_window_size,
                device='cpu',  # Will be moved with model
            )
    
    def _init_fp8(self):
        """Initialize FP8 weight quantization support."""
        self._fp8_manager: Optional[FP8WeightManager] = None
        self._fp8_supported = False
        
        if self.config.use_fp8:
            supported, msg = check_fp8_support()
            self._fp8_supported = supported
            if supported:
                self._fp8_manager = FP8WeightManager(
                    self.config.fp8_config or FP8QuantConfig()
                )
            else:
                import warnings
                warnings.warn(f"FP8 requested but not supported: {msg}")
    
    def to(self, *args, **kwargs):
        """Override to move dead tracker to correct device."""
        result = super().to(*args, **kwargs)
        # Update dead tracker device
        if self.dead_tracker is not None:
            device = self.W_enc.device
            self.dead_tracker.activation_ema = self.dead_tracker.activation_ema.to(device)
            self.dead_tracker.device = device
        return result
    
    def cuda(self, device=None):
        """Override to ensure dead tracker moves with model."""
        result = super().cuda(device)
        if self.dead_tracker is not None:
            device = self.W_enc.device
            self.dead_tracker.activation_ema = self.dead_tracker.activation_ema.to(device)
            self.dead_tracker.device = device
        return result
    
    def encode(
        self,
        x: torch.Tensor,
        return_pre_topk: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode input to sparse feature activations.
        
        Uses O(N) JumpReLU path when available (no sorting needed).
        
        Args:
            x: Input activations [batch, d_model]
            return_pre_topk: Return full pre-topk activations for aux loss
            
        Returns:
            values: Top-k feature values [batch, k]
            indices: Top-k feature indices [batch, k]
            pre_topk: Pre-topk activations [batch, n_features] if requested
        """
        if self.config.use_triton and x.is_cuda:
            # Use autograd-wrapped version for proper gradient support
            return fused_encoder_autograd(
                x, self.W_enc, self.b_enc,
                k=self.config.k,
                activation=self.config.activation,
                jump_threshold=self.config.jump_threshold,
                return_pre_topk=return_pre_topk,
                use_fused_jumprelu=self.config.use_fused_jumprelu,
            )
        else:
            return self._encode_pytorch(x, return_pre_topk)
    
    def _encode_pytorch(
        self,
        x: torch.Tensor,
        return_pre_topk: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """PyTorch fallback for encode (CPU or debugging)."""
        # Linear + activation
        pre_act = x @ self.W_enc + self.b_enc
        
        if self.config.activation == "relu":
            acts = F.relu(pre_act)
        else:  # jumprelu
            acts = torch.where(
                pre_act > self.config.jump_threshold,
                pre_act,
                torch.zeros_like(pre_act)
            )
        
        # Top-k
        values, indices = torch.topk(acts, self.config.k, dim=-1, sorted=False)
        
        pre_topk = acts if return_pre_topk else None
        return values, indices, pre_topk
    
    def decode(
        self,
        values: torch.Tensor,
        indices: torch.Tensor,
        use_fp8: Optional[bool] = None,
    ) -> torch.Tensor:
        """
        Decode sparse features back to input space.
        
        Supports FP8 weight quantization for 2x memory bandwidth reduction
        on H100/Hopper architecture.
        
        Args:
            values: Sparse feature values [batch, k]
            indices: Sparse feature indices [batch, k]
            use_fp8: Override FP8 config (None = use config setting)
            
        Returns:
            x_recon: Reconstructed activations [batch, d_model]
        """
        # Determine if FP8 should be used
        should_use_fp8 = use_fp8 if use_fp8 is not None else self.config.use_fp8
        
        if should_use_fp8 and self._fp8_supported and values.is_cuda:
            return self._decode_fp8(values, indices)
        elif self.config.use_triton and values.is_cuda:
            # Use autograd-wrapped version for proper gradient support
            return fused_decoder_autograd(values, indices, self.W_dec, self.b_dec)
        else:
            return self._decode_pytorch(values, indices)
    
    def _decode_fp8(
        self,
        values: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Decode using FP8 quantized weights."""
        # Get FP8 weights (cached)
        W_dec_fp8, scale = self._fp8_manager.quantize(self.W_dec.data)
        return fused_decoder_forward_fp8(values, indices, W_dec_fp8, scale, self.b_dec)
    
    def _decode_pytorch(
        self,
        values: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """PyTorch fallback for decode."""
        batch_size = values.shape[0]
        
        # Densify sparse activations
        sparse_acts = torch.zeros(
            batch_size, self.config.n_features,
            device=values.device, dtype=values.dtype
        )
        sparse_acts.scatter_(1, indices, values)
        
        # Dense matmul
        return sparse_acts @ self.W_dec + self.b_dec
    
    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = True,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        """
        Full forward pass: encode + decode.
        
        Args:
            x: Input activations [batch, d_model]
            return_aux: Return auxiliary data for loss computation
            
        Returns:
            x_recon: Reconstructed activations [batch, d_model]
            aux_data: Dict with 'values', 'indices', 'pre_topk' if return_aux
        """
        # Encode
        need_pre_topk = return_aux and self.config.l1_coef > 0
        values, indices, pre_topk = self.encode(x, return_pre_topk=need_pre_topk)
        
        # Decode
        x_recon = self.decode(values, indices)
        
        if return_aux:
            aux_data = {
                'values': values,
                'indices': indices,
                'pre_topk': pre_topk,
            }
            return x_recon, aux_data
        
        return x_recon, None
    
    def compute_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        aux_data: Optional[dict] = None,
        include_ghost: bool = True,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute training loss with ghost gradient support.
        
        Loss components:
            1. MSE reconstruction loss
            2. L1 sparsity penalty (optional)
            3. Ghost gradient loss for dead latent recovery (optional)
        
        Args:
            x: Original input [batch, d_model]
            x_recon: Reconstructed input [batch, d_model]
            aux_data: Auxiliary data from forward pass
            include_ghost: Include ghost gradient loss component
            
        Returns:
            total_loss: Scalar loss
            loss_dict: Dict with individual loss components
        """
        # Reconstruction loss (MSE)
        mse_loss = F.mse_loss(x_recon, x)
        
        # L1 sparsity loss on pre-topk activations
        l1_loss = torch.tensor(0.0, device=x.device)
        if self.config.l1_coef > 0 and aux_data is not None and aux_data.get('pre_topk') is not None:
            l1_loss = self.config.l1_coef * aux_data['pre_topk'].abs().mean()
        
        # Ghost gradient loss for dead latent recovery
        ghost_loss = torch.tensor(0.0, device=x.device)
        ghost_stats = {"n_dead": 0, "dead_ratio": 0.0}
        
        if (include_ghost and self.config.use_ghost_grads and 
            self.dead_tracker is not None and aux_data is not None):
            ghost_loss, ghost_stats = self._compute_ghost_loss(
                x, x_recon, aux_data['indices']
            )
        
        # L0 (for logging, not in loss)
        with torch.no_grad():
            if aux_data is not None:
                l0 = (aux_data['values'] != 0).float().sum(dim=-1).mean()
            else:
                l0 = torch.tensor(self.config.k, device=x.device)
        
        total_loss = mse_loss + l1_loss + ghost_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'mse': mse_loss.item(),
            'l1': l1_loss.item() if isinstance(l1_loss, torch.Tensor) else l1_loss,
            'ghost': ghost_loss.item() if isinstance(ghost_loss, torch.Tensor) else ghost_loss,
            'l0': l0.item(),
            'n_dead': ghost_stats.get('n_dead', 0),
            'dead_ratio': ghost_stats.get('dead_ratio', 0.0),
        }
        
        return total_loss, loss_dict
    
    def _compute_ghost_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute ghost gradient loss for dead latent recovery."""
        # Update dead tracker
        self.dead_tracker.update(indices)
        
        # Get dead mask
        dead_mask = self.dead_tracker.get_dead_mask(
            threshold=self.config.dead_threshold
        )
        n_dead = dead_mask.sum().item()
        
        if n_dead == 0:
            return torch.tensor(0.0, device=x.device), {"n_dead": 0, "dead_ratio": 0.0}
        
        # Compute residual
        residual = x - x_recon
        
        # Compute ghost grads
        ghost_grads, dead_indices, _ = compute_ghost_grads(
            residual, self.W_enc, dead_mask
        )
        
        # Compute loss (encourage dead latents to activate on high-error samples)
        loss = compute_ghost_loss(
            ghost_grads, dead_indices,
            self.config.n_features, self.config.ghost_coef
        )
        
        stats = {
            "n_dead": n_dead,
            "dead_ratio": n_dead / self.config.n_features,
        }
        
        return loss, stats
    
    @torch.no_grad()
    def normalize_decoder_(self):
        """Normalize decoder columns to unit norm (in-place)."""
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)
    
    @torch.no_grad()  
    def remove_parallel_component_(self):
        """
        Remove from W_enc the component parallel to W_dec.
        
        This prevents the encoder from learning to just invert the decoder,
        encouraging more interpretable features.
        """
        # W_enc_orthogonal = W_enc - (W_enc @ W_dec^T) * W_dec
        # For each feature i: W_enc[:, i] -= (W_enc[:, i] @ W_dec[i]) * W_dec[i]
        for i in range(self.config.n_features):
            enc_col = self.W_enc.data[:, i]
            dec_row = self.W_dec.data[i, :]
            
            # Projection of enc onto dec
            proj = (enc_col @ dec_row) * dec_row
            self.W_enc.data[:, i] -= proj
    
    def get_feature_activations(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get sparse feature activations for analysis.
        
        Args:
            x: Input [batch, d_model]
            
        Returns:
            values: Non-zero activation values [batch, k]
            indices: Feature indices [batch, k]
        """
        values, indices, _ = self.encode(x, return_pre_topk=False)
        return values, indices
    
    def reconstruct_from_features(
        self,
        feature_indices: torch.Tensor,
        feature_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Reconstruct from specified features (for interpretability).
        
        Args:
            feature_indices: Feature indices [batch, n_active]
            feature_values: Feature values [batch, n_active] (default: ones)
            
        Returns:
            recon: Reconstructed vectors [batch, d_model]
        """
        if feature_values is None:
            feature_values = torch.ones_like(feature_indices, dtype=self.W_dec.dtype)
        
        return self.decode(feature_values, feature_indices)
    
    def extra_repr(self) -> str:
        return (
            f"d_model={self.config.d_model}, "
            f"n_features={self.config.n_features}, "
            f"k={self.config.k}, "
            f"activation={self.config.activation}"
        )


class FlashSAETrainer:
    """
    Training wrapper for Flash-SAE with SOTA optimizations.
    
    Features:
        - AdamW optimizer with configurable learning rate
        - Warmup schedule
        - Decoder normalization
        - Ghost gradient tracking
        - FP8 cache invalidation
    
    Example:
        >>> sae = FlashSAE(config).cuda()
        >>> trainer = FlashSAETrainer(sae, lr=1e-4)
        >>> for batch in dataloader:
        ...     loss_dict = trainer.train_step(batch)
        ...     print(f"MSE: {loss_dict['mse']:.4f}, Dead: {loss_dict['n_dead']}")
    """
    
    def __init__(
        self,
        model: FlashSAE,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        warmup_steps: int = 1000,
        grad_clip: float = 1.0,
    ):
        self.model = model
        self.lr = lr
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
        )
        self.warmup_steps = warmup_steps
        self.step = 0
    
    def get_lr_multiplier(self) -> float:
        """Compute learning rate multiplier for warmup."""
        if self.step < self.warmup_steps:
            return self.step / self.warmup_steps
        return 1.0
    
    def train_step(self, x: torch.Tensor) -> dict:
        """
        Single training step with all SOTA optimizations.
        
        Args:
            x: Input batch [batch, d_model]
            
        Returns:
            Loss dictionary with all metrics
        """
        self.model.train()
        
        # Learning rate warmup
        lr_mult = self.get_lr_multiplier()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.lr * lr_mult
        
        # Forward
        x_recon, aux_data = self.model(x, return_aux=True)
        loss, loss_dict = self.model.compute_loss(x, x_recon, aux_data)
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        
        # Update
        self.optimizer.step()
        
        # Post-step operations
        if self.model.config.normalize_decoder:
            self.model.normalize_decoder_()
        
        # Invalidate FP8 cache (weights changed)
        if self.model._fp8_manager is not None:
            self.model._fp8_manager.invalidate_cache()
        
        self.step += 1
        loss_dict['lr'] = self.lr * lr_mult
        loss_dict['step'] = self.step
        
        return loss_dict
    
    def get_dead_latent_stats(self) -> dict:
        """Get current dead latent statistics."""
        if self.model.dead_tracker is None:
            return {"enabled": False}
        
        dead_mask = self.model.dead_tracker.get_dead_mask(
            self.model.config.dead_threshold
        )
        return {
            "enabled": True,
            "n_dead": dead_mask.sum().item(),
            "dead_ratio": dead_mask.float().mean().item(),
            "update_count": self.model.dead_tracker.update_count,
        }
