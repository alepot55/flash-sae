"""
Benchmark suite for Flash-SAE.

Measures memory bandwidth utilization and latency for:
1. Fused encoder (vs naive PyTorch)
2. Fused decoder (vs naive PyTorch)
3. Full forward pass
4. Memory usage comparison
"""

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Tuple, Callable
from dataclasses import dataclass

# Add parent directory to path for local imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F

# Optional imports for pretty output
try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


@dataclass
class BenchmarkResult:
    """Result of a single benchmark."""
    name: str
    time_ms: float
    memory_mb: float
    bandwidth_gbps: float
    flops: float = 0.0


def benchmark_fn(
    fn: Callable,
    warmup: int = 10,
    iterations: int = 100,
) -> Tuple[float, float]:
    """
    Benchmark a function.
    
    Returns:
        avg_time_ms: Average time in milliseconds
        peak_memory_mb: Peak memory usage in MB
    """
    # Warmup
    for _ in range(warmup):
        fn()
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time_ms = (end - start) / iterations * 1000
    peak_memory_mb = torch.cuda.max_memory_allocated() / 1024**2
    
    return avg_time_ms, peak_memory_mb


def calculate_encoder_bandwidth(
    batch: int,
    d_model: int,
    n_features: int,
    k: int,
    dtype: torch.dtype,
    time_ms: float,
) -> float:
    """Calculate memory bandwidth for encoder in GB/s."""
    bytes_per_elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    
    # Naive: read X + W_enc, write pre_act + post_act, read post_act, write topk
    # Fused: read X + W_enc, write topk only
    
    read_bytes = (
        batch * d_model * bytes_per_elem +  # X
        d_model * n_features * bytes_per_elem  # W_enc (amortized across batch)
    )
    write_bytes = batch * k * bytes_per_elem * 2  # values + indices
    
    total_bytes = read_bytes + write_bytes
    bandwidth_gbps = total_bytes / (time_ms / 1000) / 1e9
    
    return bandwidth_gbps


def calculate_decoder_bandwidth(
    batch: int,
    d_model: int,
    n_features: int,
    k: int,
    dtype: torch.dtype,
    time_ms: float,
) -> float:
    """Calculate memory bandwidth for decoder in GB/s."""
    bytes_per_elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    
    # Sparse: read k rows of W_dec per sample + values/indices, write x_recon
    read_bytes = (
        batch * k * bytes_per_elem * 2 +  # values + indices
        batch * k * d_model * bytes_per_elem  # k rows of W_dec per sample
    )
    write_bytes = batch * d_model * bytes_per_elem
    
    total_bytes = read_bytes + write_bytes
    bandwidth_gbps = total_bytes / (time_ms / 1000) / 1e9
    
    return bandwidth_gbps


def benchmark_encoder_naive(
    x: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    k: int,
) -> Callable:
    """Naive PyTorch encoder."""
    def fn():
        pre_act = x @ W_enc + b_enc
        acts = F.relu(pre_act)
        values, indices = torch.topk(acts, k, dim=-1)
        return values, indices
    return fn


def benchmark_encoder_fused(
    x: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    k: int,
) -> Callable:
    """Fused Triton encoder."""
    from flash_sae.kernels.encoder import fused_encoder_forward
    
    def fn():
        return fused_encoder_forward(x, W_enc, b_enc, k)
    return fn


def benchmark_decoder_naive(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
    n_features: int,
) -> Callable:
    """Naive PyTorch decoder (densify + matmul)."""
    batch = values.shape[0]
    
    def fn():
        sparse_acts = torch.zeros(
            batch, n_features,
            device=values.device, dtype=values.dtype
        )
        sparse_acts.scatter_(1, indices, values)
        return sparse_acts @ W_dec + b_dec
    return fn


def benchmark_decoder_fused(
    values: torch.Tensor,
    indices: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
) -> Callable:
    """Fused Triton decoder."""
    from flash_sae.kernels.decoder import fused_decoder_forward
    
    def fn():
        return fused_decoder_forward(values, indices, W_dec, b_dec)
    return fn


def run_benchmarks(
    batch_sizes: list = [256, 512, 1024, 2048],
    d_model: int = 4096,
    n_features: int = 65536,
    k: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Run full benchmark suite."""
    print(f"\n{'='*70}")
    print("Flash-SAE Benchmark Suite")
    print(f"{'='*70}")
    print(f"Config: d_model={d_model}, n_features={n_features}, k={k}, dtype={dtype}")
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"{'='*70}\n")
    
    results = []
    
    for batch in batch_sizes:
        print(f"\n--- Batch size: {batch} ---\n")
        
        # Create tensors
        x = torch.randn(batch, d_model, device=device, dtype=dtype)
        W_enc = torch.randn(d_model, n_features, device=device, dtype=dtype)
        b_enc = torch.zeros(n_features, device=device, dtype=dtype)
        W_dec = torch.randn(n_features, d_model, device=device, dtype=dtype)
        b_dec = torch.zeros(d_model, device=device, dtype=dtype)
        
        # Pre-compute sparse activations for decoder benchmarks
        with torch.no_grad():
            pre_act = x @ W_enc + b_enc
            acts = F.relu(pre_act)
            values, indices = torch.topk(acts, k, dim=-1)
        
        # Encoder benchmarks
        try:
            # Naive
            naive_enc_fn = benchmark_encoder_naive(x, W_enc, b_enc, k)
            naive_enc_time, naive_enc_mem = benchmark_fn(naive_enc_fn)
            naive_enc_bw = calculate_encoder_bandwidth(
                batch, d_model, n_features, k, dtype, naive_enc_time
            )
            
            results.append(BenchmarkResult(
                name=f"Encoder Naive (B={batch})",
                time_ms=naive_enc_time,
                memory_mb=naive_enc_mem,
                bandwidth_gbps=naive_enc_bw,
            ))
            
            print(f"Encoder Naive:  {naive_enc_time:.3f} ms, {naive_enc_mem:.1f} MB, {naive_enc_bw:.1f} GB/s")
            
            # Fused
            fused_enc_fn = benchmark_encoder_fused(x, W_enc, b_enc, k)
            fused_enc_time, fused_enc_mem = benchmark_fn(fused_enc_fn)
            fused_enc_bw = calculate_encoder_bandwidth(
                batch, d_model, n_features, k, dtype, fused_enc_time
            )
            
            results.append(BenchmarkResult(
                name=f"Encoder Fused (B={batch})",
                time_ms=fused_enc_time,
                memory_mb=fused_enc_mem,
                bandwidth_gbps=fused_enc_bw,
            ))
            
            speedup = naive_enc_time / fused_enc_time
            mem_saved = (naive_enc_mem - fused_enc_mem) / naive_enc_mem * 100
            print(f"Encoder Fused:  {fused_enc_time:.3f} ms, {fused_enc_mem:.1f} MB, {fused_enc_bw:.1f} GB/s")
            print(f"  -> Speedup: {speedup:.2f}x, Memory saved: {mem_saved:.1f}%")
        except Exception as e:
            print(f"Encoder benchmark failed: {e}")
        
        # Decoder benchmarks
        try:
            # Naive
            naive_dec_fn = benchmark_decoder_naive(values, indices, W_dec, b_dec, n_features)
            naive_dec_time, naive_dec_mem = benchmark_fn(naive_dec_fn)
            naive_dec_bw = calculate_decoder_bandwidth(
                batch, d_model, n_features, k, dtype, naive_dec_time
            )
            
            results.append(BenchmarkResult(
                name=f"Decoder Naive (B={batch})",
                time_ms=naive_dec_time,
                memory_mb=naive_dec_mem,
                bandwidth_gbps=naive_dec_bw,
            ))
            
            print(f"Decoder Naive:  {naive_dec_time:.3f} ms, {naive_dec_mem:.1f} MB, {naive_dec_bw:.1f} GB/s")
            
            # Fused
            fused_dec_fn = benchmark_decoder_fused(values, indices, W_dec, b_dec)
            fused_dec_time, fused_dec_mem = benchmark_fn(fused_dec_fn)
            fused_dec_bw = calculate_decoder_bandwidth(
                batch, d_model, n_features, k, dtype, fused_dec_time
            )
            
            results.append(BenchmarkResult(
                name=f"Decoder Fused (B={batch})",
                time_ms=fused_dec_time,
                memory_mb=fused_dec_mem,
                bandwidth_gbps=fused_dec_bw,
            ))
            
            speedup = naive_dec_time / fused_dec_time
            mem_saved = (naive_dec_mem - fused_dec_mem) / naive_dec_mem * 100 if naive_dec_mem > 0 else 0
            print(f"Decoder Fused:  {fused_dec_time:.3f} ms, {fused_dec_mem:.1f} MB, {fused_dec_bw:.1f} GB/s")
            print(f"  -> Speedup: {speedup:.2f}x, Memory saved: {mem_saved:.1f}%")
        except Exception as e:
            print(f"Decoder benchmark failed: {e}")
        
        # Cleanup
        del x, W_enc, b_enc, W_dec, b_dec, values, indices
        gc.collect()
        torch.cuda.empty_cache()
    
    # Print summary table
    if HAS_TABULATE and results:
        print(f"\n{'='*70}")
        print("Summary")
        print(f"{'='*70}")
        
        table = [
            [r.name, f"{r.time_ms:.3f}", f"{r.memory_mb:.1f}", f"{r.bandwidth_gbps:.1f}"]
            for r in results
        ]
        headers = ["Benchmark", "Time (ms)", "Memory (MB)", "Bandwidth (GB/s)"]
        print(tabulate(table, headers=headers, tablefmt="grid"))
    
    return results


def benchmark_full_forward(
    batch: int = 2048,
    d_model: int = 4096,
    n_features: int = 65536,
    k: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Benchmark full FlashSAE forward pass."""
    from flash_sae import FlashSAE, FlashSAEConfig
    
    print(f"\n{'='*70}")
    print("Full Forward Pass Benchmark")
    print(f"{'='*70}")
    
    config = FlashSAEConfig(
        d_model=d_model,
        n_features=n_features,
        k=k,
        dtype=dtype,
        use_triton=True,
        use_ghost_grads=False,  # Disable for clean timing
    )
    
    model = FlashSAE(config).to(device)
    x = torch.randn(batch, d_model, device=device, dtype=dtype)
    
    # Triton version
    def triton_forward():
        return model(x, return_aux=False)
    
    triton_time, triton_mem = benchmark_fn(triton_forward)
    
    # PyTorch version
    model.config.use_triton = False
    
    def pytorch_forward():
        return model(x, return_aux=False)
    
    pytorch_time, pytorch_mem = benchmark_fn(pytorch_forward)
    
    print(f"PyTorch: {pytorch_time:.3f} ms, {pytorch_mem:.1f} MB")
    print(f"Triton:  {triton_time:.3f} ms, {triton_mem:.1f} MB")
    print(f"Speedup: {pytorch_time / triton_time:.2f}x")
    print(f"Memory saved: {(pytorch_mem - triton_mem) / pytorch_mem * 100:.1f}%")


def benchmark_ghost_grads(
    batch: int = 2048,
    d_model: int = 4096,
    n_features: int = 65536,
    dead_ratio: float = 0.05,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Benchmark ghost gradient computation."""
    from flash_sae.kernels.ghost_grads import compute_ghost_grads
    
    print(f"\n{'='*70}")
    print("Ghost Gradients Benchmark")
    print(f"{'='*70}")
    print(f"Config: batch={batch}, d_model={d_model}, n_features={n_features}")
    print(f"Dead ratio: {dead_ratio*100:.1f}% ({int(n_features * dead_ratio)} dead)")
    
    residual = torch.randn(batch, d_model, device=device, dtype=dtype)
    W_enc = torch.randn(d_model, n_features, device=device, dtype=dtype)
    
    n_dead = int(n_features * dead_ratio)
    dead_mask = torch.zeros(n_features, dtype=torch.bool, device=device)
    dead_mask[:n_dead] = True
    
    # Naive approach: full matmul + mask
    def naive_ghost():
        full_grads = residual @ W_enc
        return full_grads[:, dead_mask]
    
    # Sparse approach
    def sparse_ghost():
        return compute_ghost_grads(residual, W_enc, dead_mask)
    
    naive_time, naive_mem = benchmark_fn(naive_ghost)
    sparse_time, sparse_mem = benchmark_fn(sparse_ghost)
    
    print(f"Naive (full matmul): {naive_time:.3f} ms, {naive_mem:.1f} MB")
    print(f"Sparse (masked):     {sparse_time:.3f} ms, {sparse_mem:.1f} MB")
    print(f"Speedup: {naive_time / sparse_time:.2f}x")


def benchmark_fp8(
    batch: int = 2048,
    d_model: int = 4096,
    n_features: int = 65536,
    k: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Benchmark FP8 decoder vs BF16."""
    from flash_sae.kernels.fp8_weights import (
        check_fp8_support, quantize_to_fp8, fused_decoder_forward_fp8
    )
    from flash_sae.kernels.decoder import fused_decoder_forward
    
    supported, msg = check_fp8_support()
    if not supported:
        print(f"FP8 not supported: {msg}")
        return
    
    print(f"\n{'='*70}")
    print("FP8 Decoder Benchmark")
    print(f"{'='*70}")
    print(f"Config: batch={batch}, d_model={d_model}, n_features={n_features}, k={k}")
    
    values = torch.randn(batch, k, device=device, dtype=dtype)
    indices = torch.stack([
        torch.randperm(n_features, device=device)[:k]
        for _ in range(batch)
    ])
    W_dec = torch.randn(n_features, d_model, device=device, dtype=dtype) * 0.1
    b_dec = torch.zeros(d_model, device=device, dtype=dtype)
    
    # BF16 decoder
    def bf16_decode():
        return fused_decoder_forward(values, indices, W_dec, b_dec)
    
    # FP8 decoder
    W_dec_fp8, scale = quantize_to_fp8(W_dec)
    
    def fp8_decode():
        return fused_decoder_forward_fp8(values, indices, W_dec_fp8, scale, b_dec)
    
    bf16_time, bf16_mem = benchmark_fn(bf16_decode)
    fp8_time, fp8_mem = benchmark_fn(fp8_decode)
    
    # Memory analysis
    bf16_weight_mb = W_dec.numel() * 2 / 1024**2
    fp8_weight_mb = W_dec_fp8.numel() * 1 / 1024**2
    
    print(f"BF16 Decoder: {bf16_time:.3f} ms, {bf16_mem:.1f} MB")
    print(f"FP8 Decoder:  {fp8_time:.3f} ms, {fp8_mem:.1f} MB")
    print(f"Speedup: {bf16_time / fp8_time:.2f}x")
    print(f"Weight memory: BF16={bf16_weight_mb:.1f}MB, FP8={fp8_weight_mb:.1f}MB ({bf16_weight_mb/fp8_weight_mb:.1f}x compression)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flash-SAE Benchmarks")
    parser.add_argument("--batch", type=int, nargs="+", default=[256, 512, 1024, 2048])
    parser.add_argument("--d-model", type=int, default=4096)
    parser.add_argument("--n-features", type=int, default=65536)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--full", action="store_true", help="Run full forward benchmark")
    parser.add_argument("--ghost", action="store_true", help="Run ghost grads benchmark")
    parser.add_argument("--fp8", action="store_true", help="Run FP8 benchmark")
    parser.add_argument("--all", action="store_true", help="Run all benchmarks")
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("CUDA not available, exiting.")
        exit(1)
    
    if args.all:
        run_benchmarks(
            batch_sizes=args.batch,
            d_model=args.d_model,
            n_features=args.n_features,
            k=args.k,
        )
        benchmark_full_forward(
            batch=args.batch[-1],
            d_model=args.d_model,
            n_features=args.n_features,
            k=args.k,
        )
        benchmark_ghost_grads(
            batch=args.batch[-1],
            d_model=args.d_model,
            n_features=args.n_features,
        )
        benchmark_fp8(
            batch=args.batch[-1],
            d_model=args.d_model,
            n_features=args.n_features,
            k=args.k,
        )
    elif args.full:
        benchmark_full_forward(
            batch=args.batch[0],
            d_model=args.d_model,
            n_features=args.n_features,
            k=args.k,
        )
    elif args.ghost:
        benchmark_ghost_grads(
            batch=args.batch[0],
            d_model=args.d_model,
            n_features=args.n_features,
        )
    elif args.fp8:
        benchmark_fp8(
            batch=args.batch[0],
            d_model=args.d_model,
            n_features=args.n_features,
            k=args.k,
        )
    else:
        run_benchmarks(
            batch_sizes=args.batch,
            d_model=args.d_model,
            n_features=args.n_features,
            k=args.k,
        )
