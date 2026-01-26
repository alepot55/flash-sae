<div align="center">

# Flash-SAE ⚡

**High-Performance Triton Kernels for Sparse Autoencoders**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.4+](https://img.shields.io/badge/pytorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Triton 3.0+](https://img.shields.io/badge/triton-3.0+-6366f1.svg)](https://github.com/openai/triton)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-19%2F19%20passing-success.svg)]()

*Memory-optimized implementation of Top-K Sparse Autoencoders for mechanistic interpretability research.*

<img src="assets/architecture.png" alt="Flash-SAE Architecture" width="700">

</div>

---

## Highlights

- **13.6× decoder speedup** via sparse gather operations
- **97% memory reduction** by never materializing dense activations  
- **Ghost Gradients** for dead latent recovery
- **FP8 quantization** support (Ada Lovelace+)
- Drop-in PyTorch replacement with full `autograd` support

## Benchmarks

<table>
<tr>
<td><img src="assets/benchmark_comparison.png" alt="Benchmark Comparison" width="450"></td>
<td><img src="assets/memory_efficiency.png" alt="Memory Efficiency" width="450"></td>
</tr>
</table>

| Operation | PyTorch | Flash-SAE | Speedup | Memory Saved |
|-----------|---------|-----------|---------|--------------|
| Encoder | 22.9 ms | 21.7 ms | 1.06× | 20% |
| Decoder | 18.0 ms | 1.3 ms | **13.6×** | 97% |
| Full Forward | 40.9 ms | 23.0 ms | 1.78× | 25% |

*Benchmarked on RTX 4070, batch=1024, d_model=4096, n_features=65536, k=64, bfloat16*

<details>
<summary><strong>Why is the decoder so much faster?</strong></summary>

The decoder exploits **sparsity**: instead of dense matrix multiplication with all 65,536 features, Flash-SAE reads only the `k=64` active features per sample. This reduces memory bandwidth from O(batch × n_features × d_model) to O(batch × k × d_model)—a 1000× reduction.

</details>

## Installation

```bash
# From source (recommended)
git clone https://github.com/YOUR_USERNAME/flash-sae.git
cd flash-sae
pip install -e ".[dev]"

# Or directly
pip install flash-sae
```

**Requirements:**
- Python ≥ 3.10
- PyTorch ≥ 2.4.0  
- Triton ≥ 3.0.0
- CUDA-capable GPU (Ampere+ recommended)

## Quick Start

```python
import torch
from flash_sae import FlashSAE, FlashSAEConfig

# Configure SAE
config = FlashSAEConfig(
    d_model=4096,        # LLM hidden dimension
    n_features=65536,    # Dictionary size (16× expansion)
    k=64,                # Top-k sparsity
    activation="relu",   # or "jumprelu"
    use_ghost_grads=True,
)

# Create and use
sae = FlashSAE(config).cuda()
x = torch.randn(1024, 4096, device='cuda', dtype=torch.bfloat16)

# Forward pass
x_recon, aux_data = sae(x, return_aux=True)

# Training
loss, loss_dict = sae.compute_loss(x, x_recon, aux_data)
print(f"MSE: {loss_dict['mse']:.4f}, L0: {loss_dict['l0']:.1f}")
```

## Training on LLM Activations

Flash-SAE includes a complete training example on GPT-2 activations:

```bash
python examples/train_gpt2_demo.py
```

<img src="assets/training_curves.png" alt="Training Curves" width="700">

**Features:**
- Native PyTorch hooks for activation capture (no TransformerLens dependency)
- Streaming dataset with shuffle buffer
- Ghost Gradient recovery for dead latents
- Real-time visualization of training dynamics

<details>
<summary><strong>Training code example</strong></summary>

```python
from flash_sae import FlashSAE, FlashSAEConfig, FlashSAETrainer

config = FlashSAEConfig(
    d_model=768,          # GPT-2 hidden dim
    n_features=24576,     # 32× expansion
    k=32,
    use_ghost_grads=True,
    ghost_coef=0.1,
)

sae = FlashSAE(config).cuda()
trainer = FlashSAETrainer(sae, lr=1e-4, warmup_steps=1000)

for batch in dataloader:
    loss_dict = trainer.train_step(batch)
    
    if step % 100 == 0:
        dead_pct = 100 * loss_dict['dead_ratio']
        print(f"Step {step}: MSE={loss_dict['mse']:.4f}, Dead={dead_pct:.1f}%")
```

</details>

## Architecture

```
Input x [batch, d_model]
         │
         ▼
┌─────────────────────────────────────────┐
│     FUSED ENCODER (Triton Kernel)       │
│  ┌─────────────────────────────────┐    │
│  │ 1. Linear: x @ W_enc + b_enc    │    │
│  │ 2. Activation: ReLU / JumpReLU  │    │
│  │ 3. TopK: Select k largest       │    │
│  └─────────────────────────────────┘    │
│  Memory: O(batch × k) not O(batch × N)  │
└─────────────────────────────────────────┘
         │
         ▼
  Sparse [batch, k] values + indices
         │
         ▼
┌─────────────────────────────────────────┐
│     FUSED DECODER (Triton Kernel)       │
│  ┌─────────────────────────────────┐    │
│  │ Sparse gather: Σᵢ aᵢ·W_dec[iₖ]  │    │
│  │ Reads only k rows, not all N    │    │
│  └─────────────────────────────────┘    │
└─────────────────────────────────────────┘
         │
         ▼
Output x̂ [batch, d_model]
```

## API Reference

### FlashSAEConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `d_model` | int | - | Input/output dimension |
| `n_features` | int | - | Dictionary size |
| `k` | int | 64 | Top-k sparsity |
| `activation` | str | `"relu"` | `"relu"` or `"jumprelu"` |
| `jump_threshold` | float | 0.0 | JumpReLU threshold |
| `l1_coef` | float | 0.0 | L1 sparsity penalty |
| `use_ghost_grads` | bool | False | Enable ghost gradient loss |
| `ghost_coef` | float | 0.1 | Ghost gradient coefficient |
| `dead_threshold` | float | 0.001 | EMA threshold for dead detection |
| `normalize_decoder` | bool | True | Unit-norm decoder columns |
| `dtype` | dtype | `bfloat16` | Computation precision |
| `use_triton` | bool | True | Use Triton kernels |

### FlashSAE Methods

```python
# Encoding
values, indices, pre_topk = sae.encode(x, return_pre_topk=True)

# Decoding  
x_recon = sae.decode(values, indices)

# Full forward
x_recon, aux_data = sae(x, return_aux=True)

# Loss computation
loss, loss_dict = sae.compute_loss(x, x_recon, aux_data)

# Training utilities
sae.normalize_decoder_()       # Unit-norm columns
sae.remove_parallel_component_()  # Orthogonalize encoder
```

## Project Structure

```
flash-sae/
├── flash_sae/
│   ├── __init__.py          # Public API exports
│   ├── sae.py               # FlashSAE, FlashSAEConfig, FlashSAETrainer
│   └── kernels/
│       ├── encoder.py       # Fused encoder kernel + autograd
│       ├── decoder.py       # Fused decoder kernel + autograd  
│       ├── topk.py          # TopK selection kernel
│       └── ghost_grads.py   # Dead latent tracking
├── examples/
│   └── train_gpt2_demo.py   # Training on GPT-2 activations
├── benchmarks/
│   └── benchmark.py         # Performance benchmarks
├── tests/
│   └── test_sae.py          # Unit tests (19 tests)
├── scripts/
│   └── generate_figures.py  # Generate README figures
└── assets/                  # Figures for documentation
```

## Running Tests

```bash
pytest tests/ -v
```

```
tests/test_sae.py::TestTopK::test_topk_values_match PASSED
tests/test_sae.py::TestEncoder::test_encoder_output_shape PASSED
tests/test_sae.py::TestEncoder::test_encoder_relu_correctness PASSED
tests/test_sae.py::TestDecoder::test_decoder_output_shape PASSED
tests/test_sae.py::TestFlashSAE::test_sae_forward PASSED
tests/test_sae.py::TestGhostGrads::test_ghost_grads_computation PASSED
tests/test_sae.py::TestFP8::test_fp8_decoder_correctness PASSED
...
============================== 19 passed ==============================
```

## Running Benchmarks

```bash
python benchmarks/benchmark.py --batch 256 512 1024 2048
```

<img src="assets/speedup_scaling.png" alt="Speedup Scaling" width="500">

## Roadmap

- [ ] Multi-GPU training with FSDP
- [ ] Streaming inference for long sequences
- [ ] Integration with TransformerLens
- [ ] Pre-trained SAE checkpoints for popular models
- [ ] Hopper-optimized kernels (TMA, wgmma)

## Citation

```bibtex
@software{flash_sae,
  title = {Flash-SAE: High-Performance Triton Kernels for Sparse Autoencoders},
  author = {YOUR_NAME},
  year = {2026},
  url = {https://github.com/YOUR_USERNAME/flash-sae},
}
```

## References

- Templeton et al. (2024). [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html). Anthropic.
- Bricken et al. (2023). [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html). Anthropic.
- Tillet et al. (2019). [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf).

## License

MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

**[Documentation](https://github.com/YOUR_USERNAME/flash-sae#readme)** · 
**[Issues](https://github.com/YOUR_USERNAME/flash-sae/issues)** · 
**[Discussions](https://github.com/YOUR_USERNAME/flash-sae/discussions)**

</div>
