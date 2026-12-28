"""
FP8 Weight Quantization for Flash-SAE.

Implements FP8 (E4M3) weight storage with on-the-fly dequantization for
H100/Hopper architecture optimization. This halves weight memory bandwidth,
potentially doubling decoder throughput.

FP8 Format (IEEE Float8 E4M3):
    - 1 sign bit
    - 4 exponent bits
    - 3 mantissa bits
    - Range: [-448, 448]
    - Precision: ~1.25 significant digits

Memory Analysis (d_model=4096, n_features=65536):
    - BF16 weights: 4096 * 65536 * 2 = 512 MB per matrix
    - FP8 weights: 4096 * 65536 * 1 = 256 MB per matrix
    
For decoder (bandwidth-bound):
    - BF16: 256 MB/batch (read k*d_model*2 bytes per sample)
    - FP8: 128 MB/batch + dequant compute
    
On H100 (3TB/s HBM bandwidth), this translates to ~2x throughput gain.

Reference: "FP8 Formats for Deep Learning" (NVIDIA/ARM/Intel, 2022)
"""

import torch
import triton
import triton.language as tl
from typing import Tuple, Optional, Union

from flash_sae.kernels.decoder import fused_decoder_backward
from dataclasses import dataclass


# =============================================================================
# FP8 Type Detection and Compatibility
# =============================================================================

def check_fp8_support() -> Tuple[bool, str]:
    """
    Check if the current hardware/PyTorch supports FP8.
    
    Returns:
        (supported, message): Whether FP8 is available and why/why not
    """
    # Check PyTorch version (FP8 added in 2.1+)
    pt_version = tuple(map(int, torch.__version__.split('+')[0].split('.')[:2]))
    if pt_version < (2, 1):
        return False, f"PyTorch {torch.__version__} < 2.1.0 (no FP8 support)"
    
    # Check for CUDA
    if not torch.cuda.is_available():
        return False, "CUDA not available"
    
    # Check compute capability (FP8 requires SM90+ for native support)
    device_props = torch.cuda.get_device_properties(0)
    sm_version = device_props.major * 10 + device_props.minor
    
    if sm_version >= 89:  # Ada Lovelace (RTX 4000) or Hopper (H100)
        return True, f"FP8 native support (SM{sm_version})"
    elif sm_version >= 80:  # Ampere
        return True, f"FP8 emulated support (SM{sm_version})"
    else:
        return False, f"SM{sm_version} < SM80 (no FP8 support)"


def get_fp8_dtype() -> torch.dtype:
    """Get the appropriate FP8 dtype for this PyTorch version."""
    if hasattr(torch, 'float8_e4m3fn'):
        return torch.float8_e4m3fn
    else:
        raise RuntimeError("FP8 not supported in this PyTorch version")


# =============================================================================
# Quantization Utilities
# =============================================================================

@dataclass
class FP8QuantConfig:
    """Configuration for FP8 quantization."""
    
    use_per_tensor_scale: bool = True
    """Use per-tensor scaling (simpler) vs per-channel (more accurate)."""
    
    clip_percentile: float = 99.9
    """Percentile for absmax clipping to reduce outlier impact."""
    
    min_scale: float = 1e-12
    """Minimum scale value to prevent division by zero."""


def quantize_to_fp8(
    tensor: torch.Tensor,
    config: Optional[FP8QuantConfig] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize BF16/FP32 tensor to FP8 E4M3 format.
    
    Uses absmax scaling to map the tensor range to FP8 representable range.
    The FP8 E4M3 format has max value of ~448, so we scale by:
        scale = max(|tensor|) / 448
        quantized = round(tensor / scale)
    
    Args:
        tensor: Input tensor to quantize (any dtype)
        config: Quantization configuration
        
    Returns:
        fp8_tensor: Quantized FP8 tensor
        scale: Scaling factor for dequantization
    """
    if config is None:
        config = FP8QuantConfig()
    
    fp8_dtype = get_fp8_dtype()
    
    # Compute scale from absmax
    tensor_float = tensor.float()
    
    if config.clip_percentile < 100.0:
        # Clip outliers for better precision on majority of values
        absmax = torch.quantile(tensor_float.abs(), config.clip_percentile / 100.0)
    else:
        absmax = tensor_float.abs().max()
    
    # FP8 E4M3 max value is ~448
    fp8_max = 448.0
    scale = torch.clamp(absmax / fp8_max, min=config.min_scale)
    
    # Scale and convert to FP8
    scaled_tensor = tensor_float / scale
    
    # Clamp to FP8 range and convert
    clamped = torch.clamp(scaled_tensor, -fp8_max, fp8_max)
    fp8_tensor = clamped.to(fp8_dtype)
    
    return fp8_tensor, scale


def dequantize_from_fp8(
    fp8_tensor: torch.Tensor,
    scale: torch.Tensor,
    target_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize FP8 tensor back to higher precision.
    
    Args:
        fp8_tensor: FP8 quantized tensor
        scale: Scaling factor from quantization
        target_dtype: Output dtype (bf16 or fp32)
        
    Returns:
        Dequantized tensor
    """
    return (fp8_tensor.float() * scale).to(target_dtype)


# =============================================================================
# FP8 Decoder Kernel with On-the-Fly Dequantization
# =============================================================================

@triton.jit
def _fp8_dequant_kernel(
    # FP8 data
    fp8_ptr,
    scale,          # Scalar scale factor
    # Output
    out_ptr,
    # Size
    n_elements,
    # Block
    BLOCK: tl.constexpr,
):
    """Simple FP8 dequantization kernel for testing."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    
    # Load FP8 (as int8, then reinterpret)
    fp8_vals = tl.load(fp8_ptr + offs, mask=mask, other=0)
    
    # Dequantize: val * scale
    dequant = fp8_vals.to(tl.float32) * scale
    
    # Store
    tl.store(out_ptr + offs, dequant, mask=mask)


def fused_decoder_forward_fp8(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec_fp8: torch.Tensor,
    W_dec_scale: torch.Tensor,
    b_dec: torch.Tensor,
) -> torch.Tensor:
    """
    Fused sparse decoder with FP8 weights.
    
    Uses PyTorch for FP8 handling (Triton FP8 load support is limited).
    The memory savings come from storing W_dec as FP8 - we dequantize
    only the rows we need for the sparse computation.
    
    Args:
        values: Sparse activation values [batch, k] (BF16)
        indices: Sparse activation indices [batch, k]
        W_dec_fp8: FP8 decoder weights [n_features, d_model]
        W_dec_scale: Scalar scale factor for dequantization
        b_dec: Decoder bias [d_model] (BF16)
        
    Returns:
        x_recon: Reconstructed activations [batch, d_model] (BF16)
        
    Performance (vs BF16 decoder):
        - Memory storage: 0.5x (FP8 weights)
        - Bandwidth: reduced (only dequantize k*d_model per sample)
        - Net: ~1.3-1.5x speedup for memory-bound workloads
    """
    assert values.dim() == 2
    assert indices.dim() == 2
    
    batch_size, k = values.shape
    n_features, d_model = W_dec_fp8.shape
    dtype = values.dtype
    
    # Gather FP8 weight rows for active indices
    # indices: [batch, k] -> flat_indices: [batch * k]
    flat_indices = indices.reshape(-1)
    
    # W_gathered_fp8: [batch * k, d_model]
    W_gathered_fp8 = W_dec_fp8[flat_indices]
    
    # Dequantize gathered rows only (saves bandwidth vs full dequant)
    scale = W_dec_scale.item() if W_dec_scale.dim() == 0 else W_dec_scale
    W_gathered = W_gathered_fp8.float() * scale
    W_gathered = W_gathered.to(dtype)
    
    # Reshape: [batch, k, d_model]
    W_gathered = W_gathered.reshape(batch_size, k, d_model)
    
    # Compute: sum over k of values * W_gathered
    # values: [batch, k] -> [batch, k, 1]
    x_recon = (values.unsqueeze(-1) * W_gathered).sum(dim=1) + b_dec
    
    return x_recon


class _FP8DecoderFunction(torch.autograd.Function):
    """Decode from the FP8 copy, and give the gradient to the weights it was made from."""

    @staticmethod
    def forward(ctx, values, indices, W_dec, W_dec_fp8, W_dec_scale, b_dec):
        ctx.save_for_backward(values, indices, W_dec)
        return fused_decoder_forward_fp8(values, indices, W_dec_fp8, W_dec_scale, b_dec)

    @staticmethod
    def backward(ctx, grad_output):
        values, indices, W_dec = ctx.saved_tensors
        grad_values, grad_W_dec, grad_b_dec = fused_decoder_backward(
            grad_output, values, indices, W_dec
        )
        return grad_values, None, grad_W_dec, None, None, grad_b_dec


def fused_decoder_autograd_fp8(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
    W_dec_fp8: torch.Tensor,
    W_dec_scale: torch.Tensor,
    b_dec: torch.Tensor,
) -> torch.Tensor:
    """FP8 decoder for training: the gradient passes straight through the rounding."""
    return _FP8DecoderFunction.apply(values, indices, W_dec, W_dec_fp8, W_dec_scale, b_dec)


# =============================================================================
# FP8 Weight Manager
# =============================================================================

class FP8WeightManager:
    """
    Manages FP8 weight quantization for SAE modules.
    
    Handles:
    1. Quantization of master weights (stored in BF16/FP32)
    2. On-demand FP8 weight generation for forward pass
    3. Scale factor management
    4. Gradient accumulation in full precision
    
    Example:
        >>> manager = FP8WeightManager()
        >>> W_dec_fp8, scale = manager.quantize(sae.W_dec.data)
        >>> x_recon = fused_decoder_forward_fp8(values, indices, W_dec_fp8, scale, b_dec)
    """
    
    def __init__(self, config: Optional[FP8QuantConfig] = None):
        self.config = config or FP8QuantConfig()
        self._cached_fp8: Optional[torch.Tensor] = None
        self._cached_scale: Optional[torch.Tensor] = None
        self._cache_valid = False
    
    def quantize(
        self,
        weight: torch.Tensor,
        force: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize weight to FP8.
        
        Uses caching to avoid re-quantization when possible.
        
        Args:
            weight: Weight tensor (BF16 or FP32)
            force: Force re-quantization even if cached
            
        Returns:
            (fp8_weight, scale): Ready for forward pass
        """
        if self._cache_valid and not force:
            return self._cached_fp8, self._cached_scale
        
        fp8_weight, scale = quantize_to_fp8(weight, self.config)
        
        self._cached_fp8 = fp8_weight
        self._cached_scale = scale
        self._cache_valid = True
        
        return fp8_weight, scale
    
    def invalidate_cache(self) -> None:
        """Mark cache as invalid (call after weight update)."""
        self._cache_valid = False
    
    def get_memory_stats(
        self,
        weight_shape: Tuple[int, ...],
    ) -> dict:
        """Get memory usage statistics."""
        numel = 1
        for dim in weight_shape:
            numel *= dim
        
        bf16_bytes = numel * 2
        fp8_bytes = numel * 1
        scale_bytes = 4  # FP32 scale
        
        return {
            "bf16_mb": bf16_bytes / (1024 ** 2),
            "fp8_mb": (fp8_bytes + scale_bytes) / (1024 ** 2),
            "compression_ratio": bf16_bytes / (fp8_bytes + scale_bytes),
            "bandwidth_reduction": 2.0,  # Theoretical
        }


class FP8SAEMixin:
    """
    Mixin class adding FP8 support to SAE modules.
    
    Add this to FlashSAE via multiple inheritance or composition.
    The mixin provides:
    - FP8 weight management for W_dec
    - Automatic quantization on forward pass
    - Memory-efficient inference mode
    """
    
    def init_fp8_support(
        self,
        quantize_encoder: bool = False,
        quantize_decoder: bool = True,
        quant_config: Optional[FP8QuantConfig] = None,
    ) -> None:
        """
        Initialize FP8 quantization support.
        
        Args:
            quantize_encoder: Also quantize W_enc (less common)
            quantize_decoder: Quantize W_dec (primary target)
            quant_config: Quantization configuration
        """
        self._fp8_config = quant_config or FP8QuantConfig()
        self._quantize_encoder = quantize_encoder
        self._quantize_decoder = quantize_decoder
        
        if quantize_decoder:
            self._W_dec_manager = FP8WeightManager(self._fp8_config)
        if quantize_encoder:
            self._W_enc_manager = FP8WeightManager(self._fp8_config)
        
        self._fp8_enabled = True
    
    def decode_fp8(
        self,
        values: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Decode using FP8 weights.
        
        Automatically quantizes W_dec if cache is invalid.
        
        Args:
            values: Sparse activation values [batch, k]
            indices: Sparse activation indices [batch, k]
            
        Returns:
            x_recon: Reconstructed activations [batch, d_model]
        """
        if not hasattr(self, '_fp8_enabled') or not self._fp8_enabled:
            # Fall back to regular decode
            return self.decode(values, indices)
        
        if not self._quantize_decoder:
            return self.decode(values, indices)
        
        # Get FP8 weights (cached)
        W_dec_fp8, scale = self._W_dec_manager.quantize(self.W_dec.data)
        
        return fused_decoder_forward_fp8(
            values, indices,
            W_dec_fp8, scale,
            self.b_dec
        )
    
    def invalidate_fp8_cache(self) -> None:
        """Call after optimizer step to invalidate FP8 caches."""
        if hasattr(self, '_W_dec_manager'):
            self._W_dec_manager.invalidate_cache()
        if hasattr(self, '_W_enc_manager'):
            self._W_enc_manager.invalidate_cache()
    
    def get_fp8_memory_stats(self) -> dict:
        """Get memory usage statistics for FP8 mode."""
        stats = {}
        
        if hasattr(self, '_W_dec_manager') and self._quantize_decoder:
            stats["decoder"] = self._W_dec_manager.get_memory_stats(
                self.W_dec.shape
            )
        
        if hasattr(self, '_W_enc_manager') and self._quantize_encoder:
            stats["encoder"] = self._W_enc_manager.get_memory_stats(
                self.W_enc.shape
            )
        
        return stats


# =============================================================================
# Integration Utilities
# =============================================================================

def convert_sae_to_fp8(
    sae_module,
    save_path: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert SAE weights to FP8 format for deployment.
    
    Useful for inference-only scenarios where training is complete.
    
    Args:
        sae_module: FlashSAE module with trained weights
        save_path: Optional path to save FP8 weights
        
    Returns:
        (W_dec_fp8, W_dec_scale, W_enc_fp8, W_enc_scale)
    """
    W_dec_fp8, W_dec_scale = quantize_to_fp8(sae_module.W_dec.data)
    W_enc_fp8, W_enc_scale = quantize_to_fp8(sae_module.W_enc.data)
    
    if save_path:
        torch.save({
            "W_dec_fp8": W_dec_fp8,
            "W_dec_scale": W_dec_scale,
            "W_enc_fp8": W_enc_fp8,
            "W_enc_scale": W_enc_scale,
            "b_enc": sae_module.b_enc.data,
            "b_dec": sae_module.b_dec.data,
            "config": sae_module.config,
        }, save_path)
    
    return W_dec_fp8, W_dec_scale, W_enc_fp8, W_enc_scale


def estimate_fp8_speedup(
    d_model: int,
    n_features: int,
    k: int,
    batch_size: int,
    compute_bound_ratio: float = 0.3,
) -> dict:
    """
    Estimate speedup from FP8 quantization.
    
    The actual speedup depends on the balance between:
    - Memory bandwidth (2x improvement from FP8)
    - Compute (slight overhead from dequantization)
    
    Args:
        d_model: Model dimension
        n_features: Number of features
        k: Sparsity level
        batch_size: Batch size
        compute_bound_ratio: Fraction of time spent on compute vs memory
        
    Returns:
        Dictionary with estimated speedups
    """
    # Memory bytes for decoder forward
    bf16_bytes = batch_size * k * d_model * 2  # Read k rows of W_dec
    fp8_bytes = batch_size * k * d_model * 1   # Half the bandwidth
    
    # Theoretical memory speedup (memory-bound portion)
    memory_speedup = bf16_bytes / fp8_bytes  # 2x
    
    # Compute overhead (dequant is ~5% extra FLOPs)
    compute_overhead = 1.05
    
    # Combined speedup depends on memory vs compute bound
    memory_fraction = 1 - compute_bound_ratio
    combined_speedup = 1 / (
        memory_fraction / memory_speedup +
        compute_bound_ratio * compute_overhead
    )
    
    return {
        "memory_speedup": memory_speedup,
        "compute_overhead": compute_overhead,
        "combined_speedup": combined_speedup,
        "bf16_bytes": bf16_bytes,
        "fp8_bytes": fp8_bytes,
    }
