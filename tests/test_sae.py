import pytest
import torch

from flash_sae import SAE, Trainer

D, N, K = 12, 40, 4


def trained(device, **options):
    sae = SAE(D, N, K, **options).to(device)
    trainer = Trainer(sae, lr=1e-2, warmup_steps=5, threshold_start=5, threshold_beta=0.9)
    data = (torch.randn(2048, 5) @ torch.randn(5, D)).to(device)
    losses = [trainer.step(data[torch.randint(0, 2048, (128,))])["mse"].item() for _ in range(60)]
    return sae, losses, data[:64]


def test_training_lowers_the_error(device):
    _, losses, _ = trained(device)
    assert sum(losses[-10:]) < 0.3 * sum(losses[:10])


def test_sparse_and_dense_agree(device):
    sae, _, x = trained(device)
    values, indices = sae.encode_sparse(x)
    dense = torch.zeros(len(x), N, device=device).scatter(1, indices, values)
    torch.testing.assert_close(dense, sae.encode(x))
    torch.testing.assert_close(sae.decode_sparse(values, indices), sae(x))


def test_after_training_a_token_does_not_depend_on_the_others(device):
    sae, _, x = trained(device, variant="batchtopk")
    torch.testing.assert_close(sae.encode(x)[:1], sae.encode(x[:1]))
    assert (sae.encode(x) > 0).sum(1).float().mean().item() == pytest.approx(K, abs=1.5)


@pytest.mark.parametrize("options", [dict(), dict(variant="batchtopk", groups=(10, 30))])
def test_files(tmp_path, options):
    sae, _, x = trained("cpu", **options)
    sae.save(tmp_path)
    again = SAE.load(tmp_path)
    assert again.config() == {**sae.config(), "groups": again.groups}
    assert torch.equal(again(x), sae(x))


@pytest.mark.parametrize("variant", ["topk", "batchtopk"])
def test_sae_lens_reads_the_files(tmp_path, variant):
    sae_lens = pytest.importorskip("sae_lens")
    sae, _, x = trained("cpu", variant=variant)
    sae.save_for_sae_lens(tmp_path)
    other = sae_lens.SAE.load_from_disk(tmp_path)
    torch.testing.assert_close(other.encode(x), sae.encode(x))
    torch.testing.assert_close(other(x), sae(x))


@pytest.mark.parametrize(
    "bad", [dict(k=0), dict(k=N + 1), dict(groups=(10, 10)), dict(variant="relu")]
)
def test_wrong_options_are_refused(bad):
    with pytest.raises(ValueError):
        SAE(**dict(d_model=D, n_features=N, k=K) | bad)
