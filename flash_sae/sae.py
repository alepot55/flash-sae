"""The sparse autoencoder: weights, use after training, files."""

import json
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from flash_sae import backend
from flash_sae.select import top_batch, top_rows

Variant = Literal["topk", "batchtopk"]


class SAE(nn.Module):
    """
    acts  = relu((x - b_dec) @ W_enc.T + b_enc), of which the largest are kept
    x_hat = acts @ W_dec + b_dec

    `W_enc` and `W_dec` are both [n_features, d_model]: one row for each feature.

    variant    "topk" keeps k activations for each token. "batchtopk" keeps k times the number
               of tokens over the whole batch in training, and after training all those above
               `threshold`, so that a token does not depend on the others.
    groups     sizes that add up to n_features. More than one makes a Matryoshka SAE: the
               first group rebuilds the input by itself, then the first two, and so on.
    """

    def __init__(
        self,
        d_model: int,
        n_features: int,
        k: int,
        variant: Variant = "topk",
        groups: tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.groups = tuple(groups or (n_features,))
        if variant not in ("topk", "batchtopk"):
            raise ValueError(f"variant is 'topk' or 'batchtopk', not {variant!r}")
        if sum(self.groups) != n_features or min(self.groups) < 1:
            raise ValueError(f"groups {self.groups} do not add up to {n_features} features")
        if not 0 < k <= n_features:
            raise ValueError(f"k must be between 1 and {n_features}, not {k}")
        self.d_model, self.n_features, self.k, self.variant = d_model, n_features, k, variant
        W_dec = torch.randn(n_features, d_model)
        W_dec /= W_dec.norm(dim=-1, keepdim=True)
        self.W_dec = nn.Parameter(W_dec)
        self.W_enc = nn.Parameter(W_dec.clone())
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.register_buffer("threshold", torch.tensor(-1.0))

    def activations(self, x: torch.Tensor) -> torch.Tensor:
        """All the activations, before the selection."""
        return torch.relu(torch.addmm(self.b_enc, x - self.b_dec, self.W_enc.T))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The activations kept, in a [tokens, n_features] matrix that is 0 elsewhere."""
        acts = self.activations(x)
        if self.variant == "batchtopk":
            if self.threshold >= 0:
                return acts * (acts > self.threshold)
            values, indices = top_batch(acts, self.k * len(x))
            return torch.zeros_like(acts).view(-1).scatter(0, indices, values).view_as(acts)
        values, indices = torch.topk(acts, self.k, dim=-1, sorted=False)
        return torch.zeros_like(acts).scatter(-1, indices, values)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    @torch.no_grad()
    def encode_sparse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Values and indices of the k largest activations of each token, [tokens, k] both."""
        return top_rows(self.activations(x), self.k)

    @torch.no_grad()
    def decode_sparse(self, values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """The input rebuilt from a few features for each token."""
        tokens, k = indices.shape
        start = torch.arange(0, tokens * k + 1, k, dtype=torch.int32, device=indices.device)
        bags = backend.Bags(start, indices.reshape(-1).int(), values.reshape(-1).contiguous())
        return backend.decode(bags, self.W_dec, self.b_dec)[0]

    def config(self) -> dict:
        names = ("d_model", "n_features", "k", "variant", "groups")
        return {name: getattr(self, name) for name in names}

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(self.config(), indent=2) + "\n")
        save_file(contiguous(self.state_dict()), folder / "sae.safetensors")

    @classmethod
    def load(cls, folder: str | Path, device: str | torch.device = "cpu") -> "SAE":
        folder = Path(folder)
        sae = cls(**json.loads((folder / "config.json").read_text()))
        sae.load_state_dict(load_file(folder / "sae.safetensors"))
        return sae.to(device)

    def save_for_sae_lens(self, folder: str | Path, metadata: dict | None = None) -> None:
        """Files that `SAE.load_from_disk` of SAELens reads, for its tools and for SAEBench.

        BatchTopK goes out as JumpReLU, which is what it is once it has a threshold.
        """
        config = {
            "d_in": self.d_model,
            "d_sae": self.n_features,
            "dtype": "float32",
            "device": "cpu",
            "apply_b_dec_to_input": True,
            "normalize_activations": "none",
            "reshape_activations": "none",
            "metadata": metadata or {},
        }
        weights = {
            "W_enc": self.W_enc.T,
            "W_dec": self.W_dec,
            "b_enc": self.b_enc,
            "b_dec": self.b_dec,
        }
        if self.variant == "topk":
            config |= {"architecture": "topk", "k": self.k, "rescale_acts_by_decoder_norm": False}
        else:
            if self.threshold < 0:
                raise ValueError("a BatchTopK SAE has no threshold before it is trained")
            config |= {"architecture": "jumprelu"}
            weights["threshold"] = self.threshold.expand(self.n_features)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cfg.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(contiguous(weights), folder / "sae_weights.safetensors")

    def extra_repr(self) -> str:
        return ", ".join(f"{name}={value!r}" for name, value in self.config().items())


def contiguous(tensors: dict) -> dict:
    return {name: tensor.detach().cpu().clone().contiguous() for name, tensor in tensors.items()}
