# Flash-SAE

A sparse autoencoder for PyTorch. Its decoder runs on an NVIDIA GPU, is written in [Triton](https://triton-lang.org/), and reads only the features in use.

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/features-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/features-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/features-wide-light.svg">
  <img src=".github/readme/features-narrow-light.svg" width="100%" alt="A grey field that stands for 65,536 features, with 64 green squares for those that one token uses. Below it, the time of the decoder: 18.0 milliseconds in PyTorch on all 65,536, and 1.3 in Flash-SAE on the 64 in use.">
</picture></p>

Inside a language model each token is hundreds or thousands of numbers, its activations. A sparse autoencoder describes them with a few patterns, called features, from a long list, so that people can study the model. The grey field is a list of 65,536. The green squares stand for the 64 that one token uses, drawn larger to be seen. Their places are an example. The bars are the time of the decoder alone, the step from the features back to the activations, on an RTX 4070 with 1,024 tokens at a time.

## Try it

It needs Python 3.10 or later and Linux, the only system Triton has packages for. `pip` installs PyTorch and Triton.

```bash
git clone https://github.com/alepot55/flash-sae
cd flash-sae
pip install -e .
python benchmarks/benchmark.py --batch 1024
```

The benchmark needs an NVIDIA GPU. It times the encoder and the decoder, each next to the same step in plain PyTorch. Add `--full` to time the two in one run.

The library also runs without a GPU, all in PyTorch:

```python
import torch
from flash_sae import FlashSAE, FlashSAEConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
config = FlashSAEConfig(
    d_model=768,  # model width
    n_features=24576,  # list length
    k=32,  # features per token
    activation="relu",
    use_ghost_grads=False,
    dtype=torch.float32,
)
sae = FlashSAE(config).to(device)

# 1,024 tokens, 768 numbers each
x = torch.randn(1024, 768).to(device)
# the 32 features each one uses
values, indices, _ = sae.encode(x)
# and back to 768 numbers
x_hat = sae.decode(values, indices)
```

## Encoder and decoder together

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/forward-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/forward-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/forward-wide-light.svg">
  <img src=".github/readme/forward-narrow-light.svg" width="100%" alt="Encoder and decoder together. PyTorch: 22.9 milliseconds for the encoder and 18.0 for the decoder, 40.9 in all. Flash-SAE: 21.7 for the encoder and 1.3 for the decoder, 23.0 in all.">
</picture></p>

The decoder alone is 13.6 times as fast (from the times before rounding), and the two together 1.78 times. These are forward passes for a model 4,096 numbers wide, in 16-bit numbers (bfloat16).

The encoder has to compute all 65,536 features to find the 64 largest. It is a PyTorch matrix product in both rows, and takes 94 percent of the 23.0 ms.

For each token the [kernel](flash_sae/kernels/decoder.py), the function that runs on the GPU, loads 64 rows of the decoder matrix, multiplies each by its value and adds them up. The dense decoder does this with all 65,536 rows, and first fills a table of 1,024 by 65,536 numbers, 134 MB. The encoder fills such a table in both versions.

## Train it

Train with the kernel off ([Limits](#limits) says why), then switch it on. This continues the example above:

```python
from flash_sae import FlashSAETrainer

sae.config.use_triton = False
trainer = FlashSAETrainer(sae, lr=1e-4)
for step in range(10):
    # your activations here
    x = torch.randn(1024, 768).to(device)
    losses = trainer.train_step(x)
# error, and features per token
print(losses["mse"], losses["l0"])
sae.config.use_triton = True
```

The trainer uses the AdamW optimizer with a linear warm-up of 1,000 steps (`warmup_steps`), clips the gradient at 1.0 and brings each row of the decoder back to length 1 after every step.

<details>
<summary>Train on the activations of GPT-2</summary>
<br>

```bash
pip install matplotlib tqdm datasets "transformers<5" "huggingface_hub<1"
python examples/train_gpt2_demo.py --no-ghost-grads
```

The script reads the output of layer 6 of GPT-2, counted from 0, trains 24,576 features for 2,000 steps and saves a plot of the losses in `outputs/`. It also runs without a GPU. With one it trains through the kernel, and the Python loop under [Limits](#limits) takes 2,048 rounds a step. GPT-2 runs once, on the first 16,384 tokens of WikiText-2, and every step draws its batch from the same 10,000 activations. For a real training feed `train_step` with more text.

The options are `--num-steps`, `--batch-size`, `--layer`, `--expansion`, `--k`, `--lr`, `--log-every` and `--output-dir`. With `huggingface_hub` 1 or later the script stops, because it asks for the dataset by its old name, `wikitext`.

</details>

## Limits

- **The comparison is with a dense decoder.** PyTorch's `embedding_bag` gives the same result and also skips the zeros. That path is not measured here.
- **The times come from one card, an RTX 4070.** They are written in [generate_figures.py](scripts/generate_figures.py), and the raw output of the benchmark is not in the repository. Each total equals the encoder plus the decoder to the decimal, so read it as a sum.
- **The kernel is for the forward pass.** Its backward pass, which training needs, is a Python loop: 65,536 rounds for 1,024 tokens with 64 features each. With `use_triton=True` the penalty `l1_coef` has no effect on the gradient.
- **Ghost gradients are on by default: switch them off.** They are a term of the loss that should revive the features no token uses. Here the term rewards a larger error, and on a GPU it has no gradient once 32 features are dead.
- **Use `relu`.** `jumprelu` drops the features below a threshold. With a threshold above 0, `encode` on a GPU returns 0 for every index when all tokens have at least `k` features above it.
- **8-bit weights (FP8) have no measured speed.** `use_fp8=True` keeps an 8-bit copy next to the decoder weights and decodes from it in PyTorch. The decoder weights then get no gradient.
- **In bfloat16 the kernel rounds at each of the 64 additions.** The tests compare it with the dense result only in 32-bit numbers.

## Reference

<details>
<summary>Every option of <code>FlashSAEConfig</code></summary>
<br>

- `d_model=4096`: width of the language model
- `n_features=65536`: length of the list of features
- `k=64`: features kept for each token
- `activation="jumprelu"`: `"relu"` or `"jumprelu"`. The same thing while the threshold is 0
- `jump_threshold=0.0`: `jumprelu` sets what is not above it to 0
- `use_fused_jumprelu=True`: on a GPU with a threshold above 0, selects with a Triton kernel. See Limits
- `dtype=torch.bfloat16`: precision of the weights. The input must have the same
- `use_triton=True`: uses the kernels when the input is on a GPU
- `normalize_decoder=True`: keeps each row of the decoder at length 1
- `dec_init_norm=0.08`: spread of the first decoder weights, when `normalize_decoder` is off
- `l1_coef=0.0`: weight of a penalty on large feature values (L1). On a GPU it needs `use_triton=False`
- `use_ghost_grads=True`: adds the ghost term to the loss. See Limits
- `ghost_coef=0.1`: weight of the ghost term
- `dead_threshold=0.01`: a feature is dead when the moving average of its uses in a batch is below this. Counted from the 100th batch
- `ghost_window_size=1000`: has no effect
- `use_fp8=False`: decodes from an 8-bit copy of the weights on a GPU. See Limits
- `fp8_config=None`: `FP8QuantConfig`, from `flash_sae.kernels.fp8_weights`

</details>

<details>
<summary>Methods and functions</summary>
<br>

On a `FlashSAE`:

- `encode(x)`: values and indices of the `k` features. With `return_pre_topk=True` also the values of all features before the selection
- `decode(values, indices)`: the activations rebuilt from them
- `sae(x)`: both steps. Returns the rebuilt activations and a dictionary with `values`, `indices` and `pre_topk`
- `compute_loss(x, x_hat, aux)`: the loss to train on, and its parts: `mse`, `l1`, `ghost`, `l0` (features used per token), `n_dead`, `dead_ratio`
- `reconstruct_from_features(indices)`: what a set of features stands for, each with value 1 unless you pass `feature_values`
- `normalize_decoder_()`: brings each row of the decoder to length 1
- `remove_parallel_component_()`: removes from each encoder column its part along the decoder row of the same feature

In `flash_sae`:

- `fused_decoder_forward(values, indices, W_dec, b_dec)`: the decoder kernel alone, for your own weights
- `fused_encoder_forward(x, W_enc, b_enc, k)`: the encoder alone
- `compute_ghost_grads`, `compute_ghost_loss`, `DeadLatentTracker`: the parts of the ghost term
- `fused_topk(x, k)`: a selection kernel the library does not use. It does not compile with Triton 3.9, and fails above 4,096 features

`flash_sae.kernels` also has the 8-bit functions. `convert_sae_to_fp8(sae, path)` saves the weights in FP8. `estimate_fp8_speedup` is a formula, with no measurement behind it.

</details>

<details>
<summary>Work on the code</summary>
<br>

```bash
pip install -e ".[dev]"
pytest
```

The 19 tests need a CUDA GPU. Without one `pytest` skips them all. `benchmark.py` also has `--ghost`, `--fp8` and `--all`, and `--d-model`, `--n-features` and `--k` for other sizes. [draw.py](.github/readme/draw.py) draws the figures of this page. See [CONTRIBUTING.md](CONTRIBUTING.md).

</details>

<details>
<summary>Cite it, and the papers behind it</summary>
<br>

```bibtex
@software{flash_sae,
  title = {Flash-SAE: Triton Kernels for Sparse Autoencoders},
  author = {Alessandro Potenza},
  year = {2026},
  url = {https://github.com/alepot55/flash-sae},
}
```

- Sparse autoencoders on language models: [Bricken et al. 2023](https://transformer-circuits.pub/2023/monosemantic-features/index.html), [Templeton et al. 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
- Keeping the `k` largest features: [Gao et al. 2024](https://arxiv.org/abs/2406.04093)
- JumpReLU: [Rajamanoharan et al. 2024](https://arxiv.org/abs/2407.14435)
- Ghost gradients: [Jermyn and Templeton 2024](https://transformer-circuits.pub/2024/jan-update/index.html)
- Triton: [Tillet et al. 2019](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)

</details>

[MIT licence](LICENSE). Written by [Alessandro Potenza](https://alepot55.github.io/alepot55/projects/flash-sae/).
