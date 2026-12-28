"""The hand-written backward passes against autograd, on the CPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flash_sae import FlashSAE, FlashSAEConfig, FlashSAETrainer
from flash_sae.kernels import (
    DeadLatentTracker,
    compute_ghost_loss,
    dequantize_from_fp8,
    fused_decoder_autograd_fp8,
    fused_decoder_backward,
    fused_encoder_autograd,
    quantize_to_fp8,
)
from flash_sae.kernels.decoder import fused_decoder_forward_pytorch

BATCH, D, N, K = 16, 12, 40, 5


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def leaf(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.float64, requires_grad=True)


def features() -> torch.Tensor:
    return torch.stack([torch.randperm(N)[:K] for _ in range(BATCH)])


def test_decoder_backward_matches_autograd():
    values, W_dec, b_dec, indices = leaf(BATCH, K), leaf(N, D), leaf(D), features()
    out = fused_decoder_forward_pytorch(values, indices, W_dec, b_dec)
    grad = torch.randn_like(out)
    expected = torch.autograd.grad(out, (values, W_dec, b_dec), grad)
    got = fused_decoder_backward(grad, values.detach(), indices, W_dec.detach())
    for g, e in zip(got, expected):
        torch.testing.assert_close(g, e)


@pytest.mark.parametrize(("activation", "threshold"), [("relu", 0.0), ("jumprelu", 0.7)])
@pytest.mark.parametrize("l1", [0.0, 0.3])
def test_encoder_backward_matches_autograd(activation, threshold, l1):
    x, W_enc, b_enc = leaf(BATCH, D), leaf(D, N), leaf(N)
    # Fewer than K active features in some samples: zeros are selected too
    b = b_enc - 5
    weight = torch.randn(BATCH, K, dtype=torch.float64)

    def loss(values, pre_topk):
        return (values * weight).sum() + (l1 * pre_topk.abs().sum() if l1 else 0)

    values, indices, pre = fused_encoder_autograd(
        x, W_enc, b, K, activation, threshold, return_pre_topk=bool(l1)
    )
    assert (values == 0).any() and (values != 0).any()
    got = torch.autograd.grad(loss(values, pre), (x, W_enc, b_enc))

    pre_act = x @ W_enc + b_enc - 5
    acts = torch.where(pre_act > threshold, pre_act, 0.0)
    expected = torch.autograd.grad(loss(acts.gather(1, indices), acts), (x, W_enc, b_enc))
    for g, e in zip(got, expected):
        torch.testing.assert_close(g, e)


def test_fp8_weights_get_a_gradient():
    values, W_dec, b_dec = (leaf(*s).float().detach().requires_grad_() for s in [(BATCH, K), (N, D), (D,)])
    indices = features()
    fp8, scale = quantize_to_fp8(W_dec.detach())
    out = fused_decoder_autograd_fp8(values, indices, W_dec, fp8, scale, b_dec)
    rounded = dequantize_from_fp8(fp8, scale, torch.float32)
    torch.testing.assert_close(out, fused_decoder_forward_pytorch(values, indices, rounded, b_dec))
    out.sum().backward()
    assert W_dec.grad[indices.unique()].abs().sum() > 0


def ghost_setup():
    x, x_recon = leaf(BATCH, D), leaf(BATCH, D)
    W_enc, b_enc, W_dec = leaf(D, N), leaf(N), leaf(N, D)
    dead = torch.zeros(N, dtype=torch.bool)
    dead[:7] = True
    return x, x_recon, W_enc, b_enc, W_dec, dead


def test_ghost_loss_reaches_only_the_dead_features():
    x, x_recon, W_enc, b_enc, W_dec, dead = ghost_setup()
    loss = compute_ghost_loss(x, x_recon, W_enc, b_enc, W_dec, dead)
    assert loss.item() == pytest.approx(F.mse_loss(x_recon, x).item(), rel=1e-5)
    loss.backward()
    assert x.grad is None and x_recon.grad is None
    assert (W_enc.grad[:, dead].abs().sum(0) > 0).all() and (W_dec.grad[dead].abs().sum(1) > 0).all()
    assert W_enc.grad[:, ~dead].abs().sum() == 0 and W_dec.grad[~dead].abs().sum() == 0


def test_following_the_ghost_gradient_turns_dead_features_towards_the_error():
    x, x_recon, W_enc, b_enc, W_dec, dead = ghost_setup()
    residual = (x - x_recon).detach()

    def alignment() -> float:
        with torch.no_grad():
            acts = torch.exp(x @ W_enc[:, dead] + b_enc[dead])
            return F.cosine_similarity(acts @ W_dec[dead], residual).mean().item()

    before = alignment()
    optimizer = torch.optim.SGD([W_enc, b_enc, W_dec], lr=0.5)
    for _ in range(50):
        optimizer.zero_grad()
        compute_ghost_loss(x, x_recon, W_enc, b_enc, W_dec, dead).backward()
        optimizer.step()
    assert alignment() > before + 0.1


def test_ghost_loss_is_finite_in_16_bits_with_large_activations():
    x, x_recon, W_enc, b_enc, W_dec, dead = (t.detach().to(torch.bfloat16) * 100 for t in ghost_setup())
    loss = compute_ghost_loss(x, x_recon, W_enc, b_enc, W_dec, dead != 0)
    assert torch.isfinite(loss)


def test_a_feature_selected_with_value_0_is_not_used():
    config = FlashSAEConfig(d_model=D, n_features=N, k=K, dtype=torch.float32, use_ghost_grads=True)
    sae = FlashSAE(config)
    with torch.no_grad():
        sae.b_enc.fill_(-100.0)
    x = torch.randn(BATCH, D)
    for _ in range(100):
        _, stats = sae.compute_loss(x, *sae(x))
    assert stats["n_dead"] == N


def test_window_size_sets_the_memory_of_the_tracker():
    assert DeadLatentTracker(4, window_size=10, device="cpu").decay == pytest.approx(0.9)


def test_remove_parallel_component():
    sae = FlashSAE(FlashSAEConfig(d_model=D, n_features=N, k=K, dtype=torch.float64))
    sae.remove_parallel_component_()
    dots = (sae.W_enc.T * sae.W_dec).sum(dim=1)
    torch.testing.assert_close(dots, torch.zeros_like(dots))


@pytest.mark.parametrize("ghost", [False, True])
def test_training_lowers_the_error(ghost):
    config = FlashSAEConfig(d_model=D, n_features=N, k=K, dtype=torch.float32, use_ghost_grads=ghost)
    trainer = FlashSAETrainer(FlashSAE(config), lr=1e-2, warmup_steps=10)
    data = torch.randn(4096, 3) @ torch.randn(3, D)
    losses = [trainer.train_step(data[torch.randint(0, 4096, (256,))])["mse"] for _ in range(300)]
    assert sum(losses[-10:]) < 0.5 * sum(losses[:10])
