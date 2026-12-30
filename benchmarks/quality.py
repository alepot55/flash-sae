"""Trains the same SAE with each library on the same activations, and compares error and time.

    python benchmarks/quality.py --variant batchtopk --tokens 10_000_000 --out quality.jsonl

One batch of activations of a language model goes to every library in turn. The clock of each
runs only during its own step. The error is the fraction of variance unexplained (FVU) on
activations that nobody trained on.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.rivals import LIBRARIES
from benchmarks.step import matryoshka_groups, versions


class Activations:
    """Batches of [tokens, d_model] from the output of a layer, shuffled in a buffer."""

    def __init__(self, model: str, layer: int, tokens: int, device: str = "cuda"):
        from datasets import load_dataset
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model, dtype=torch.bfloat16).to(device).eval()
        self.model.layers = self.model.layers[: layer + 1]
        self.model.norm = torch.nn.Identity()
        self.d_model = self.model.config.hidden_size
        self.data = iter(load_dataset("monology/pile-uncopyrighted", split="train", streaming=True))
        self.tokens, self.device = tokens, device
        self.buffer = torch.empty(0, self.d_model, device=device)

    @torch.no_grad()
    def harvest(self) -> torch.Tensor:
        ids = []
        while len(ids) < 32 * 256:
            ids += self.tokenizer(next(self.data)["text"][:20_000])["input_ids"]
        ids = torch.tensor(ids[: 32 * 256], device=self.device).view(32, 256)
        # The first tokens of a context have activations many times larger than the others
        return self.model(ids).last_hidden_state[:, 4:].reshape(-1, self.d_model).float()

    def __iter__(self):
        while True:
            if len(self.buffer) < 32 * self.tokens:
                fresh = [self.buffer]
                while sum(map(len, fresh)) < 64 * self.tokens:
                    fresh.append(self.harvest())
                self.buffer = torch.cat(fresh)
                self.buffer = self.buffer[torch.randperm(len(self.buffer), device=self.device)]
            batch, self.buffer = self.buffer[: self.tokens], self.buffer[self.tokens :]
            yield batch.clone()


@torch.no_grad()
def reconstruct(name: str, library, x: torch.Tensor) -> torch.Tensor:
    """The output of each SAE, with the selection it uses in training."""
    trainer = getattr(library, "trainer", None)
    if name == "sparsify":
        return library.sae(x).sae_out
    if name == "SAELens":
        return trainer.sae.decode(trainer.sae.encode(x))
    if name == "dictionary_learning":
        return trainer.ae.decode(trainer.ae.encode(x, use_threshold=False))
    sae = trainer.sae
    threshold = sae.threshold.clone()
    sae.threshold.fill_(-1)
    out = sae(x)
    sae.threshold.copy_(threshold)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--library", nargs="+", default=list(LIBRARIES), choices=list(LIBRARIES))
    parser.add_argument("--variant", default="batchtopk")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--n-features", type=int, default=32768)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    source = Activations(args.model, args.layer, args.batch)
    batches = iter(source)
    test = [next(batches) for _ in range(8)]
    # One scale for all: activations of mean squared length d_model
    scale = (source.d_model / torch.cat(test).pow(2).sum(-1).mean()).sqrt()
    test = [x * scale for x in test]
    groups = matryoshka_groups(args.n_features) if args.variant == "matryoshka" else None
    saes, clocks = {}, {}
    for name in args.library:
        try:
            torch.manual_seed(args.seed)
            saes[name] = LIBRARIES[name](
                source.d_model, args.n_features, args.k, args.variant, "cuda", True, groups
            )
            clocks[name] = 0.0
        except NotImplementedError:
            pass
    info = versions() | {k: str(v) for k, v in vars(args).items() if k not in ("out", "library")}
    print(json.dumps(info))
    steps = args.tokens // args.batch
    marks = {round(steps * f / 20) for f in range(1, 21)}
    for step in range(1, steps + 1):
        x = next(batches) * scale
        for name, sae in saes.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            sae.step(x)
            torch.cuda.synchronize()
            clocks[name] += time.perf_counter() - start
        if step not in marks:
            continue
        for name, sae in saes.items():
            miss = sum((reconstruct(name, sae, x) - x).pow(2).sum() for x in test)
            whole = torch.cat(test)
            fvu = (miss / (whole - whole.mean(0)).pow(2).sum()).item()
            line = dict(library=name, step=step, seconds=round(clocks[name], 2), fvu=round(fvu, 5))
            print(json.dumps(line), flush=True)
            if args.out:
                with args.out.open("a") as file:
                    file.write(json.dumps(line | info) + "\n")


if __name__ == "__main__":
    main()
