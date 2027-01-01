# Flash-SAE

Trains TopK, BatchTopK and Matryoshka sparse autoencoders in PyTorch, on one NVIDIA GPU. A single kernel, written in [Triton](https://triton-lang.org/), computes the gradient of each feature and applies Adam to it, so the gradient is never stored.

Inside a language model each token is hundreds or thousands of numbers, its activations. A sparse autoencoder describes them with a few patterns, called features, from a list of tens of thousands, so that people can study the model.

On an A100 a step is 1.3 to 4.5 times as fast as in the quickest of three other libraries. Trained on the same activations, it reaches the error of dictionary_learning in less than half the time. [Times](#times)

## Try it

It needs Python 3.10 or later. Without an NVIDIA GPU, or outside Linux, the same step runs in PyTorch.

```bash
pip install git+https://github.com/alepot55/flash-sae
```

```python
import torch
from flash_sae import SAE, Trainer

device = "cuda" if torch.cuda.is_available() else "cpu"
sae = SAE(d_model=768, n_features=24576, k=32, variant="batchtopk").to(device)
trainer = Trainer(sae)

for _ in range(10):
    # your activations here: 4,096 tokens, 768 numbers each
    x = torch.randn(4096, 768, device=device)
    stats = trainer.step(x)
print(stats["mse"].item())

sae.save("my-sae")
```

`groups=(1024, 3072, 20480)` makes a Matryoshka SAE: the first 1,024 features have to rebuild the input by themselves, then the first 4,096, then all.

## Times

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/error-over-time-dark.svg">
  <img alt="Error over training time. Flash-SAE ends after 62 seconds, dictionary_learning after 149, sparsify after 154 and SAELens after 285, with errors between 0.244 and 0.262." src="benchmarks/results/error-over-time-light.svg">
</picture>

Each library trains a TopK SAE with 32,768 features on the same 20 million activations of Qwen3 1.7B, layer 13. The error is the fraction of variance unexplained on activations that none of them trained on. It is one run with one seed. The clock counts only the training steps.

| | TopK, error | TopK, time | BatchTopK, error | BatchTopK, time |
| --- | ---: | ---: | ---: | ---: |
| **Flash-SAE** | 0.250 | 62 s | 0.253 | 58 s |
| sparsify | 0.244 | 154 s | no such variant |  |
| dictionary_learning | 0.250 | 149 s | 0.253 | 141 s |
| SAELens | 0.262 | 285 s | 0.266 | 276 s |

sparsify ends with a slightly lower error. Its loop does not clip the gradient, which may be why.

One step on 4,096 tokens, and the most memory it holds, on an A100 with 40 GB:

| Model width, features | Variant | Flash-SAE | sparsify | dictionary_learning | SAELens |
| --- | --- | ---: | ---: | ---: | ---: |
| 768, 24,576 | TopK | **9 ms, 0.8 GB** | 12 ms, 1.2 GB | 11 ms, 1.2 GB | 19 ms, 3.5 GB |
| 768, 24,576 | BatchTopK | **8 ms, 0.8 GB** | no such variant | 12 ms, 1.2 GB | 23 ms, 3.5 GB |
| 768, 24,576 | Matryoshka | **10 ms, 0.9 GB** | no such variant | 20 ms, 1.8 GB | 34 ms, 4.2 GB |
| 2,304, 65,536 | TopK | **22 ms, 4.9 GB** | 51 ms, 7.9 GB | 64 ms, 7.3 GB | 89 ms, 12.4 GB |
| 2,304, 65,536 | BatchTopK | **21 ms, 4.9 GB** | no such variant | 66 ms, 7.3 GB | 99 ms, 13.4 GB |
| 2,304, 65,536 | Matryoshka | **23 ms, 5.2 GB** | no such variant | 88 ms, 7.8 GB | 140 ms, 14.2 GB |
| 4,096, 65,536 | TopK | **35 ms, 8.2 GB** | 93 ms, 13.6 GB | 109 ms, 12.9 GB | 138 ms, 17.8 GB |
| 4,096, 65,536 | BatchTopK | **34 ms, 8.2 GB** | no such variant | 110 ms, 12.9 GB | 149 ms, 18.9 GB |
| 4,096, 65,536 | Matryoshka | **37 ms, 8.8 GB** | no such variant | 134 ms, 11.4 GB | 206 ms, 20.0 GB |
| 4,096, 131,072 | TopK | **54 ms, 16.3 GB** | 145 ms, 22.8 GB | 214 ms, 25.8 GB | 272 ms, 35.5 GB |
| 4,096, 131,072 | BatchTopK | **53 ms, 16.3 GB** | no such variant | 217 ms, 25.8 GB | 294 ms, 37.7 GB |
| 4,096, 131,072 | Matryoshka | **57 ms, 16.8 GB** | no such variant | 258 ms, 22.7 GB | out of memory |

- Each library runs its own training code in bfloat16. The times are the median of 20 steps after 5 that are not counted, on random data.
- At the smallest size the times of Flash-SAE go from 5 to 13 ms, because Python takes as long to launch the kernels as they take to run.
- No feature is unused for long enough, in so few steps, for the auxiliary loss to run. In the training above it can, after 10 million tokens.
- sparsify's training loop needs a language model, so the lines around its SAE are repeated in [rivals.py](benchmarks/rivals.py), with Adam.

## What a step does

A token uses `k` features of `n_features`, 32 of 24,576 above. A dense step multiplies by all of them, stores two gradients as large as the weights, and then reads weights, gradients and the averages of Adam again to clip, update and normalize.

| | A dense step | This one |
| --- | --- | --- |
| Encoder | matrix product | the same matrix product |
| Largest activations | `torch.topk` on all | a sample sets a threshold, one pass keeps what is above it, `torch.topk` on those |
| Decoder and error | matrix product | adds up the rows in use |
| Gradient of the weights | two matrix products, stored | only from the tokens that use the feature, not stored |
| Clipping, Adam, unit norm | a pass over all the weights for each | in the kernel that computes the gradient |

The selection is exact: when the threshold is wrong, which a count shows, `torch.topk` runs on everything.

## The same weights as dictionary_learning

The recipe is that of [Gao et al. 2024](https://arxiv.org/abs/2406.04093), with the auxiliary loss for the features that no token uses. In 32 bits a step gives the same weights, up to rounding, as `TopKTrainer`, `BatchTopKTrainer` and `MatryoshkaBatchTopKTrainer` of [dictionary_learning](https://github.com/saprmarks/dictionary_learning). [A test](tests/test_rivals.py) trains both side by side and compares every weight after every step.

On a GPU the matrix products and the gradient use bfloat16, and the weights stay in 32 bits. `Trainer(sae, dtype=torch.float32)` turns that off.

## Use it elsewhere

`sae.save_for_sae_lens("folder")` writes files that `SAE.load_from_disk` of [SAELens](https://github.com/decoderesearch/SAELens) reads. A BatchTopK or Matryoshka SAE goes out as JumpReLU, with the threshold found in training.

## Compare the libraries

```bash
pip install sae-lens eai-sparsify einops zstandard
pip install --no-deps git+https://github.com/saprmarks/dictionary_learning
python benchmarks/step.py --out step.jsonl
python benchmarks/quality.py --variant batchtopk --tokens 20_000_000 --out quality.jsonl
```

`step.py` times one training step of dictionary_learning, SAELens, [sparsify](https://github.com/EleutherAI/sparsify) and Flash-SAE, each through its own code. `quality.py` trains one SAE with each on the same activations of Qwen3 1.7B, and writes error and time. `modal_run.py` runs either on a rented GPU.

## Limits

- **One GPU.** Nothing splits the features or the tokens over several.
- **It takes activations, not a language model.** `benchmarks/quality.py` has a short class that collects them.
- **Adam still visits every feature**, because its momentum moves also the ones a batch does not use. `lazy_adam=True` skips those, as `torch.optim.SparseAdam` does. The result is not the same.
- **Only TopK and BatchTopK**, alone or with Matryoshka groups. JumpReLU and L1 training are not here.

## Work on the code

```bash
pip install -e ".[dev]"
pytest
```

The tests run every kernel program by program in [a small interpreter](tests/interpreter.py) on the CPU, compare the step with dense matrices and autograd, and compile the kernels. With a GPU they run there too.

## Papers behind it

- TopK and the auxiliary loss: [Gao et al. 2024](https://arxiv.org/abs/2406.04093)
- BatchTopK: [Bussmann et al. 2024](https://arxiv.org/abs/2412.06410)
- Matryoshka: [Bussmann et al. 2025](https://arxiv.org/abs/2503.17547)
- Selection by a sampled threshold: [Dziarmaga et al. 2026](https://arxiv.org/abs/2608.12573)
- Triton: [Tillet et al. 2019](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)

[MIT licence](LICENSE). Written by [Alessandro Potenza](https://alepot55.github.io/alepot55/projects/flash-sae/).
