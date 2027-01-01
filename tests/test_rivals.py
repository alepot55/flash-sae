"""The same weights as the trainers of dictionary_learning, step after step."""

from importlib.util import find_spec

import pytest
import torch

if find_spec("dictionary_learning") is None:
    pytest.skip("dictionary_learning is not installed", allow_module_level=True)
from benchmarks.rivals import DictionaryLearning, FlashSAE  # noqa: E402

D, N, TOKENS = 16, 48, 32


@pytest.mark.parametrize("variant", ["topk", "batchtopk", "matryoshka"])
def test_same_weights_as_dictionary_learning(device, variant):
    groups = (8, 16, 24) if variant == "matryoshka" else None
    size = dict(d_model=D, n_features=N, k=4, variant=variant, groups=groups, device=device)
    options = dict(warmup_steps=3, lr=1e-2, threshold_start_step=4)
    theirs = DictionaryLearning(**size, low=False, **options).trainer
    theirs.dead_feature_threshold = 80
    # Adam divides by the size of the gradient: where almost all of it cancels, what is left is
    # rounding, and with the usual 1e-8 it would move the weight as much as a real gradient
    theirs.optimizer.param_groups[0]["eps"] = 1e-5
    # It averages the errors of the groups after it has weighted them: 1 / groups, twice
    weights = [1 / 9] * 3 if groups else None
    mine = FlashSAE(
        **size, low=False, warmup_steps=3, lr=1e-2, threshold_start=4, dead_after=80,
        group_weights=weights, eps=1e-5,
    ).trainer  # fmt: skip

    def pairs():
        ae, sae = theirs.ae, mine.sae
        if variant == "matryoshka":
            return [(sae.W_dec, ae.W_dec), (sae.W_enc, ae.W_enc.T), (sae.b_enc, ae.b_enc), (sae.b_dec, ae.b_dec)]  # fmt: skip
        return [(sae.W_dec, ae.decoder.weight.T), (sae.W_enc, ae.encoder.weight), (sae.b_enc, ae.encoder.bias), (sae.b_dec, ae.b_dec)]  # fmt: skip

    for ours, other in pairs():
        ours.data.copy_(other)
    directions = torch.randn(6, D) * torch.logspace(1, -1, 6)[:, None]
    dead = 0
    for step in range(12):
        x = (torch.randn(TOKENS, 6) @ directions + 0.5).to(device)
        loss = theirs.update(step, x)
        stats = mine.step(x)
        dead += stats["dead"]
        assert float(stats["mse"] + stats["aux"] / 32) == pytest.approx(loss, rel=1e-4)
        for ours, other in pairs():
            torch.testing.assert_close(ours, other, rtol=2e-3, atol=3e-5)
    assert dead > 0
    assert float(mine.sae.threshold) == pytest.approx(float(theirs.ae.threshold), rel=1e-4)
