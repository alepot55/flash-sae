import pytest
import torch

from flash_sae import select


@pytest.fixture(autouse=True)
def small_samples(monkeypatch):
    monkeypatch.setattr(select, "ROW_SAMPLE", 512)
    monkeypatch.setattr(select, "BATCH_SAMPLE", 1024)


def acts(kind: str) -> torch.Tensor:
    rows, n = 6, 5000
    x = torch.rand(rows, n).clamp(min=0.0) + 0.1
    if kind == "few above 0":
        x[torch.rand_like(x) > 0.001] = 0
    if kind == "hidden from the sample":
        # The largest are all between two sampled columns: too few of the sample is above
        x[:, 0:4] += 10
    if kind == "all in the sample":
        # The threshold is so high that fewer than k pass it
        x[:, 4::9] += 10
    if kind == "all the same":
        x[:] = 1.0
    if kind == "one row has all":
        x[1:] *= 1e-3
    return x


KINDS = ["plain", "few above 0", "hidden from the sample", "all in the sample", "all the same", "one row has all"]  # fmt: skip


@pytest.mark.parametrize("kind", KINDS)
def test_top_rows_is_exact(device, kind):
    x = acts(kind).to(device)
    values, indices = select.top_rows(x, 8)
    expected = x.topk(8, dim=-1).values
    assert torch.equal(values.sort(-1, descending=True).values, expected)
    used = values > 0
    assert torch.equal(x.gather(1, indices)[used], values[used])
    for row, u in zip(indices, used, strict=True):
        assert row[u].unique().numel() == u.sum()


@pytest.mark.parametrize("kind", KINDS)
def test_top_batch_is_exact(device, kind):
    x = acts(kind).to(device)
    values, indices = select.top_batch(x, 48)
    expected = x.view(-1).topk(48).values
    assert torch.equal(values.sort(descending=True).values, expected[expected > 0])
    assert torch.equal(x.view(-1)[indices], values)
    assert indices.unique().numel() == indices.numel()


def test_a_batch_of_one_token(device):
    x = acts("plain")[:1].to(device)
    values, indices = select.top_batch(x, 8)
    assert torch.equal(values.sort(descending=True).values, x[0].topk(8).values)
    assert torch.equal(x[0][indices], values)


def test_the_filter_is_used(device, monkeypatch):
    """Without this, the tests above could all pass through torch.topk."""
    from flash_sae import backend

    if not backend.uses_triton(torch.zeros(1, device=device)):
        pytest.skip("only with the kernels")
    sizes = []
    topk = torch.topk
    monkeypatch.setattr(
        torch, "topk", lambda x, *a, **o: sizes.append(x.numel()) or topk(x, *a, **o)
    )
    x = acts("plain").to(device)
    select.top_rows(x, 8)
    select.top_batch(x, 48)
    assert max(sizes) < x.numel() / 2
