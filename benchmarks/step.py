"""Time and memory of one training step, each library through its own code.

    python benchmarks/step.py --out results.jsonl
    python benchmarks/step.py --d-model 4096 --n-features 65536 --k 64 --tokens 4096
    python benchmarks/step.py --library flash-sae --profile

Every measure runs in a process of its own. The time is the median of `--steps` steps, each
waited for, after `--warmup` steps that are not counted. The memory is the most PyTorch held
at once, weights and Adam included. The input is random directions, with a few much stronger.
"""

import argparse
import json
import multiprocessing
import statistics
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.rivals import LIBRARIES

# d_model, features, k: GPT-2 small, Gemma 2 2B, Llama 3.1 8B
SIZES = [(768, 24576, 32), (2304, 65536, 64), (4096, 65536, 64), (4096, 131072, 64)]
VARIANTS = ["topk", "batchtopk", "matryoshka"]


def matryoshka_groups(n: int) -> tuple[int, ...]:
    """Five prefixes, each twice the one before."""
    sizes = [n // 32, n // 16, n // 8, n // 4]
    return (*sizes, n - sum(sizes))


def tokens_like_activations(count: int, d_model: int, device: str) -> torch.Tensor:
    generator = torch.Generator(device).manual_seed(0)
    rank = min(d_model, 512)
    directions = torch.randn(rank, d_model, generator=generator, device=device)
    strength = torch.arange(1, rank + 1, device=device) ** -0.5
    mix = torch.randn(count, rank, generator=generator, device=device).abs() * strength
    noise = torch.randn(count, d_model, generator=generator, device=device)
    return mix @ directions + 0.1 * noise


def run(case: dict, queue) -> None:
    try:
        torch.manual_seed(0)
        d_model, n, k = case["d_model"], case["n_features"], case["k"]
        groups = matryoshka_groups(n) if case["variant"] == "matryoshka" else None
        library = LIBRARIES[case["library"]]
        torch.cuda.reset_peak_memory_stats()
        trainer = library(d_model, n, k, case["variant"], "cuda", case["bf16"], groups)
        batches = [tokens_like_activations(case["tokens"], d_model, "cuda")]
        batches += [batches[0].roll(1, 1), batches[0].flip(1)]
        times = []
        for i in range(case["warmup"] + case["steps"]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            trainer.step(batches[i % 3])
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        times = times[case["warmup"] :]
        inputs = sum(b.numel() * 4 for b in batches)
        result = {
            "ms": round(statistics.median(times), 3),
            "ms_min": round(min(times), 3),
            "ms_max": round(max(times), 3),
            "memory_gb": round((torch.cuda.max_memory_allocated() - inputs) / 1e9, 3),
        }
        if case["profile"]:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
                for i in range(5):
                    trainer.step(batches[i % 3])
                torch.cuda.synchronize()
            kernels = profiler.key_averages()
            kernels = sorted(kernels, key=lambda e: -e.self_device_time_total)[:25]
            for e in kernels:
                print(f"{e.self_device_time_total / 5000:9.3f} ms  {e.count // 5:4d}  {e.key[:90]}")
        queue.put(result)
    except NotImplementedError:
        queue.put(None)
    except torch.OutOfMemoryError:
        queue.put({"error": "out of memory"})
    except Exception as error:
        queue.put({"error": f"{type(error).__name__}: {error}"[:300]})


def versions() -> dict:
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    for name in ("triton", "sae-lens", "eai-sparsify", "dictionary-learning"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--library", nargs="+", default=list(LIBRARIES), choices=list(LIBRARIES))
    parser.add_argument("--variant", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-features", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096])
    parser.add_argument("--fp32", action="store_true", help="no bfloat16, for any library")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    size = (args.d_model, args.n_features, args.k)
    if any(size) and not all(size):
        parser.error("give --d-model, --n-features and --k together")
    spawn = multiprocessing.get_context("spawn")
    info = versions()
    print(json.dumps(info))
    for d_model, n, k in [size] if all(size) else SIZES:
        for tokens in args.tokens:
            for variant in args.variant:
                for library in args.library:
                    case = dict(
                        library=library, variant=variant, d_model=d_model, n_features=n, k=k,
                        tokens=tokens, bf16=not args.fp32, warmup=args.warmup, steps=args.steps,
                        profile=args.profile,
                    )  # fmt: skip
                    queue = spawn.Queue()
                    process = spawn.Process(target=run, args=(case, queue))
                    process.start()
                    result = queue.get()
                    process.join()
                    if result is None:
                        continue
                    del case["profile"]
                    print(json.dumps(case | result), flush=True)
                    if args.out:
                        with args.out.open("a") as file:
                            file.write(json.dumps(case | result | info) + "\n")


if __name__ == "__main__":
    main()
