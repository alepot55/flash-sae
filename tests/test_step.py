"""A training step against the same step written with dense matrices and autograd."""

import pytest
import torch

from flash_sae import SAE, Trainer, backend
from tests.reference import Reference

D, N, TOKENS = 12, 40, 24


def pair(device, **options):
    names = ("k", "variant", "groups")
    sae = SAE(D, N, **{"k": 4} | {n: options.pop(n) for n in names if n in options}).to(device)
    settings = dict(lr=1e-2, warmup_steps=2, dtype=torch.float32, dead_after=60, aux_k=3)
    trainer = Trainer(sae, **settings | options)
    return trainer, Reference(sae, trainer)


def data(device):
    # Few directions, some much stronger than others: some features are never used
    directions = torch.randn(6, D) * torch.logspace(1, -1, 6)[:, None]
    return [(torch.randn(TOKENS, 6) @ directions + 0.5).to(device) for _ in range(8)]


CASES = {
    "topk": dict(),
    "no clipping": dict(clip_grad_norm=None),
    "clipping that never acts": dict(clip_grad_norm=1e9),
    "no auxk": dict(aux_coef=0.0),
    "matryoshka topk": dict(groups=(5, 15, 20), group_weights=(0.5, 0.2, 0.3)),
    "batchtopk": dict(variant="batchtopk"),
    "matryoshka batchtopk": dict(variant="batchtopk", groups=(8, 32)),
    "k larger than the active features": dict(k=30),
    "batchtopk larger than the active features": dict(k=30, variant="batchtopk"),
}


@pytest.mark.parametrize("case", CASES)
def test_same_as_dense(device, case):
    trainer, reference = pair(device, **CASES[case])
    dead = 0
    for x in data(device):
        got, expected = trainer.step(x), reference.step(x)
        dead += got["dead"]
        assert got["dead"] == expected["dead"]
        assert float(got["mse"]) == pytest.approx(expected["mse"], rel=1e-4)
        assert float(got["aux"]) == pytest.approx(expected["aux"], rel=1e-4)
        if expected["grad_norm"] is not None:
            assert float(got["grad_norm"]) == pytest.approx(float(expected["grad_norm"]), rel=1e-4)
        for mine, theirs in zip(trainer.sae.parameters(), reference.weights, strict=True):
            torch.testing.assert_close(mine, theirs, rtol=1e-3, atol=2e-5)
    if CASES[case].get("aux_coef") != 0 and "larger" not in case:
        assert dead > 0, "the auxiliary loss was never tested"


def test_16_bits_stay_close_and_keep_their_copies_in_step(device):
    trainer, reference = pair(device, dtype=torch.bfloat16)
    start = [w.clone() for w in reference.weights]
    for x in data(device):
        trainer.step(x)
        reference.step(x)
    for low, weight in zip(trainer.low, (trainer.sae.W_dec, trainer.sae.W_enc), strict=True):
        assert torch.equal(low, weight.bfloat16())
    for mine, theirs, before in zip(trainer.sae.parameters(), reference.weights, start):
        assert (mine - theirs).norm() < 0.2 * (theirs - before).norm()


def test_lazy_adam_is_sparse_adam(device):
    """Features outside the batch do not move, and the others move as in SparseAdam."""
    trainer, _ = pair(device, lazy_adam=True, aux_coef=0.0, clip_grad_norm=None, warmup_steps=0)
    exact, _ = pair(device, aux_coef=0.0, clip_grad_norm=None, warmup_steps=0)
    exact.sae.load_state_dict(trainer.sae.state_dict())
    x = data(device)[0]
    before = trainer.sae.W_enc.detach().clone()
    trainer.step(x)
    exact.step(x)
    # From moments at 0 the two are the same: without a gradient Adam does not move
    torch.testing.assert_close(trainer.sae.W_enc, exact.sae.W_enc)
    idle = trainer.since_used > 0
    assert idle.any() and not idle.all()
    assert torch.equal(trainer.sae.W_enc[idle], before[idle])

    after = trainer.sae.W_enc.detach().clone()
    moments = [t.clone() for t in (trainer.moments[1].m, trainer.moments[1].v)]
    trainer.step(data(device)[1])
    idle = trainer.since_used >= TOKENS
    assert torch.equal(trainer.sae.W_enc[idle], after[idle])
    assert torch.equal(trainer.moments[1].m[idle], moments[0][idle])
    assert torch.equal(trainer.moments[1].v[idle], moments[1][idle])


def test_lazy_adam_updates_a_dead_feature_once(device):
    """With more places than active features, a dead one can be selected with a value of 0."""
    trainer, _ = pair(device, lazy_adam=True, k=30, clip_grad_norm=None, warmup_steps=0)
    trainer.sae.b_enc.data[:15] = -100
    seen = []
    update = backend.update
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backend, "update", lambda *a: seen.append(a[1]) or update(*a))
        dead = sum(trainer.step(x)["dead"] for x in data(device))
    assert dead > 0
    for rows in seen:
        assert rows.unique().numel() == rows.numel()


def test_continues_from_a_checkpoint(device):
    trainer, _ = pair(device)
    batches = data(device)
    for x in batches[:4]:
        trainer.step(x)
    weights = {name: w.clone() for name, w in trainer.sae.state_dict().items()}
    state = {n: v.clone() if torch.is_tensor(v) else v for n, v in trainer.state_dict().items()}
    state["moments"] = [(m.clone(), v.clone()) for m, v in state["moments"]]
    for x in batches[4:]:
        trainer.step(x)

    again, _ = pair(device)
    again.sae.load_state_dict(weights)
    again.load_state_dict(state)
    for x in batches[4:]:
        again.step(x)
    for a, b in zip(again.sae.parameters(), trainer.sae.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_the_rate_goes_up_and_down():
    trainer = Trainer(SAE(D, N, 4), steps=100, lr=1.0, warmup_steps=10, decay_start=80)
    assert [trainer.rate(s) for s in (0, 5, 10, 79, 80, 90, 100)] == [0, 0.5, 1, 1, 1, 0.5, 0]
    with pytest.raises(ValueError):
        Trainer(SAE(D, N, 4), decay_start=80)
