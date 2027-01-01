"""The training step of each library, called from its own code.

    pip install sae-lens eai-sparsify einops
    pip install --no-deps git+https://github.com/saprmarks/dictionary_learning

Each class has `step(x)`: one batch, from the activations to the new weights.
"""

import sys
import types
import warnings

import torch

STEPS = 10**6


def rate(n_features: int) -> float:
    """The rate of dictionary_learning and flash-sae, given to the others too."""
    return 2e-4 / (n_features / 2**14) ** 0.5


def import_dictionary_learning():
    """Its trainers need none of nnsight, which the package imports for another module."""
    try:
        import nnsight  # noqa: F401
    except ImportError:

        class Stub(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return type(name, (), {})

        sys.modules["nnsight"] = Stub("nnsight")
    from dictionary_learning.trainers import batch_top_k, matryoshka_batch_top_k, top_k

    return top_k, batch_top_k, matryoshka_batch_top_k


class DictionaryLearning:
    """`TopKTrainer`, `BatchTopKTrainer` and `MatryoshkaBatchTopKTrainer`."""

    name = "dictionary_learning"

    def __init__(self, d_model, n_features, k, variant, device, low, groups=None, **options):
        top_k, batch_top_k, matryoshka = import_dictionary_learning()
        common = dict(
            steps=STEPS, activation_dim=d_model, dict_size=n_features, k=k, layer=0, lm_name="",
            device=device,
        ) | options  # fmt: skip
        if variant == "topk":
            self.trainer = top_k.TopKTrainer(**common)
        elif variant == "batchtopk":
            self.trainer = batch_top_k.BatchTopKTrainer(**common)
        else:
            fractions = [size / n_features for size in groups]
            self.trainer = matryoshka.MatryoshkaBatchTopKTrainer(
                group_fractions=fractions, **common
            )
        self.low, self.device, self.steps = low, torch.device(device).type, 0

    def step(self, x):
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.low):
            loss = self.trainer.update(self.steps, x)
        self.steps += 1
        return loss


class SaeLens:
    """`SAETrainer._train_step` on the training SAE of the same name."""

    name = "SAELens"

    def __init__(self, d_model, n_features, k, variant, device, low, groups=None):
        import sae_lens
        from sae_lens.config import LoggingConfig, SAETrainerConfig
        from sae_lens.training.sae_trainer import SAETrainer

        warnings.filterwarnings("ignore")
        common = dict(d_in=d_model, d_sae=n_features, k=k, device=device)
        if variant == "topk":
            sae = sae_lens.TopKTrainingSAE(sae_lens.TopKTrainingSAEConfig(**common))
        elif variant == "batchtopk":
            sae = sae_lens.BatchTopKTrainingSAE(sae_lens.BatchTopKTrainingSAEConfig(**common))
        else:
            widths = torch.tensor(groups).cumsum(0).tolist()
            sae = sae_lens.MatryoshkaBatchTopKTrainingSAE(
                sae_lens.MatryoshkaBatchTopKTrainingSAEConfig(matryoshka_widths=widths, **common)
            )
        config = SAETrainerConfig(
            n_checkpoints=0, checkpoint_path=None, save_final_checkpoint=False,
            total_training_samples=STEPS * 4096, device=device, autocast=low, lr=rate(n_features),
            lr_end=rate(n_features) / 10,
            lr_scheduler_name="constant", lr_warm_up_steps=1000, adam_beta1=0.9,
            adam_beta2=0.999, lr_decay_steps=0, n_restart_cycles=1,
            train_batch_size_samples=4096, dead_feature_window=1000, feature_sampling_window=2000,
            logger=LoggingConfig(log_to_wandb=False),
        )  # fmt: skip
        self.trainer = SAETrainer(config, sae, iter(()))

    def step(self, x):
        out = self.trainer._train_step(self.trainer.sae, x)
        self.trainer.n_training_steps += 1
        return out.loss


class Sparsify:
    """`SparseCoder` of EleutherAI with its Triton decoder.

    Its trainer needs a language model, so the lines around the SAE are those of
    `Trainer.fit` with `optimizer="adam"`: loss, backward, gradient along the decoder, Adam,
    unit norm. That trainer does not clip the gradient.
    """

    name = "sparsify"

    def __init__(self, d_model, n_features, k, variant, device, low, groups=None):
        if variant != "topk":
            raise NotImplementedError("sparsify has no BatchTopK and no Matryoshka")
        from sparsify import SparseCoder, SparseCoderConfig

        config = SparseCoderConfig(num_latents=n_features, k=k)
        self.sae = SparseCoder(d_model, config, device=device, dtype=torch.float32)
        self.adam = torch.optim.Adam(self.sae.parameters(), lr=rate(n_features))
        self.warmup = torch.optim.lr_scheduler.LambdaLR(self.adam, lambda i: min(1, i / 1000))
        self.since_used = torch.zeros(n_features, device=device, dtype=torch.long)
        self.started = False

    def step(self, x):
        sae = self.sae
        if not self.started:
            sae.b_dec.data = x.mean(0)
            self.started = True
        dead = self.since_used > 10_000_000
        out = sae(x, dead_mask=dead)
        (out.fvu + out.auxk_loss / 32).backward()
        sae.remove_gradient_parallel_to_decoder_directions()
        self.adam.step()
        self.warmup.step()
        self.adam.zero_grad()
        sae.set_decoder_norm_to_unit_norm()
        used = torch.zeros_like(dead)
        used[out.latent_indices.flatten()] = True
        self.since_used += len(x)
        self.since_used[used] = 0
        return out.fvu


class FlashSAE:
    name = "flash-sae"

    def __init__(self, d_model, n_features, k, variant, device, low, groups=None, **options):
        import flash_sae

        kind = "topk" if variant == "topk" else "batchtopk"
        sae = flash_sae.SAE(d_model, n_features, k, kind, groups).to(device)
        dtype = torch.bfloat16 if low else torch.float32
        self.trainer = flash_sae.Trainer(sae, dtype=dtype, **options)

    def step(self, x):
        return self.trainer.step(x)["mse"]


LIBRARIES = {library.name: library for library in (DictionaryLearning, SaeLens, Sparsify, FlashSAE)}
