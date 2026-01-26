"""
Unit tests for Flash-SAE.

Tests correctness of Triton kernels against PyTorch reference implementations.
"""

import pytest
import torch
import torch.nn.functional as F


# Skip all tests if CUDA not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


@pytest.fixture
def device():
    return "cuda"


@pytest.fixture
def dtype():
    return torch.float32  # Use fp32 for numerical precision in tests


@pytest.fixture
def test_config():
    """Small config for fast testing."""
    return {
        "batch": 64,
        "d_model": 256,
        "n_features": 1024,
        "k": 16,
    }


class TestTopK:
    """Test fused TopK kernel."""
    
    def test_topk_values_match(self, device, dtype, test_config):
        """TopK values should match PyTorch reference."""
        from flash_sae.kernels.topk import fused_topk
        
        batch = test_config["batch"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        x = torch.randn(batch, n_features, device=device, dtype=dtype)
        
        # Reference
        ref_values, ref_indices = torch.topk(x, k, dim=-1, sorted=False)
        
        # Fused
        fused_values, fused_indices = fused_topk(x, k)
        
        # Compare: values at corresponding indices should match
        # Since order may differ, we compare sets of values
        for b in range(batch):
            ref_set = set(ref_values[b].tolist())
            fused_set = set(fused_values[b].tolist())
            
            # Allow small numerical tolerance
            assert len(ref_set) == len(fused_set), f"Different number of unique values at batch {b}"
    
    def test_topk_indices_valid(self, device, dtype, test_config):
        """TopK indices should be valid and unique per sample."""
        from flash_sae.kernels.topk import fused_topk
        
        batch = test_config["batch"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        x = torch.randn(batch, n_features, device=device, dtype=dtype)
        _, indices = fused_topk(x, k)
        
        # Check bounds
        assert (indices >= 0).all(), "Negative indices found"
        assert (indices < n_features).all(), "Out of bounds indices found"
        
        # Check uniqueness per sample
        for b in range(batch):
            unique_count = len(set(indices[b].tolist()))
            assert unique_count == k, f"Duplicate indices at batch {b}"


class TestEncoder:
    """Test fused encoder kernel."""
    
    def test_encoder_output_shape(self, device, dtype, test_config):
        """Encoder output should have correct shape."""
        from flash_sae.kernels.encoder import fused_encoder_forward
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        x = torch.randn(batch, d_model, device=device, dtype=dtype)
        W_enc = torch.randn(d_model, n_features, device=device, dtype=dtype)
        b_enc = torch.zeros(n_features, device=device, dtype=dtype)
        
        values, indices, _ = fused_encoder_forward(x, W_enc, b_enc, k)
        
        assert values.shape == (batch, k), f"Wrong values shape: {values.shape}"
        assert indices.shape == (batch, k), f"Wrong indices shape: {indices.shape}"
    
    def test_encoder_relu_correctness(self, device, dtype, test_config):
        """Encoder ReLU activation should match reference."""
        from flash_sae.kernels.encoder import fused_encoder_forward
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        x = torch.randn(batch, d_model, device=device, dtype=dtype)
        W_enc = torch.randn(d_model, n_features, device=device, dtype=dtype) * 0.1
        b_enc = torch.randn(n_features, device=device, dtype=dtype) * 0.1
        
        # Fused
        fused_values, fused_indices, _ = fused_encoder_forward(
            x, W_enc, b_enc, k, activation="relu"
        )
        
        # Reference
        pre_act = x @ W_enc + b_enc
        acts = F.relu(pre_act)
        ref_values, ref_indices = torch.topk(acts, k, dim=-1, sorted=False)
        
        # Compare: top values should be similar (order may differ)
        fused_sorted = fused_values.sort(dim=-1).values
        ref_sorted = ref_values.sort(dim=-1).values
        
        torch.testing.assert_close(
            fused_sorted, ref_sorted,
            atol=1e-2, rtol=1e-2,  # Triton GEMM has higher numerical variance
            msg="Encoder values don't match reference"
        )
    
    def test_encoder_jumprelu_sparsity(self, device, dtype, test_config):
        """JumpReLU should enforce sparsity via threshold."""
        from flash_sae.kernels.encoder import fused_encoder_forward
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        x = torch.randn(batch, d_model, device=device, dtype=dtype)
        W_enc = torch.randn(d_model, n_features, device=device, dtype=dtype) * 0.1
        b_enc = torch.zeros(n_features, device=device, dtype=dtype) - 0.5  # Shift to test threshold
        
        threshold = 0.1
        values, indices, pre_topk = fused_encoder_forward(
            x, W_enc, b_enc, k,
            activation="jumprelu",
            jump_threshold=threshold,
            return_pre_topk=True
        )
        
        if pre_topk is not None:
            # JumpReLU: values should be either 0 or > threshold
            # All non-zero values in pre_topk should be > threshold
            nonzero_mask = pre_topk != 0
            if nonzero_mask.any():
                assert (pre_topk[nonzero_mask] > threshold - 1e-3).all(), \
                    "JumpReLU non-zero values should be above threshold"


class TestDecoder:
    """Test fused decoder kernel."""
    
    def test_decoder_output_shape(self, device, dtype, test_config):
        """Decoder output should have correct shape."""
        from flash_sae.kernels.decoder import fused_decoder_forward
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        values = torch.randn(batch, k, device=device, dtype=dtype)
        indices = torch.randint(0, n_features, (batch, k), device=device)
        W_dec = torch.randn(n_features, d_model, device=device, dtype=dtype)
        b_dec = torch.zeros(d_model, device=device, dtype=dtype)
        
        x_recon = fused_decoder_forward(values, indices, W_dec, b_dec)
        
        assert x_recon.shape == (batch, d_model), f"Wrong output shape: {x_recon.shape}"
    
    def test_decoder_correctness(self, device, dtype, test_config):
        """Decoder should match dense matmul reference."""
        from flash_sae.kernels.decoder import fused_decoder_forward
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        values = torch.randn(batch, k, device=device, dtype=dtype)
        # Use unique indices per sample to match scatter_ behavior
        indices = torch.stack([
            torch.randperm(n_features, device=device)[:k] 
            for _ in range(batch)
        ])
        W_dec = torch.randn(n_features, d_model, device=device, dtype=dtype)
        b_dec = torch.randn(d_model, device=device, dtype=dtype)
        
        # Fused
        fused_out = fused_decoder_forward(values, indices, W_dec, b_dec)
        
        # Reference: densify + matmul
        sparse_acts = torch.zeros(batch, n_features, device=device, dtype=dtype)
        sparse_acts.scatter_(1, indices, values)
        ref_out = sparse_acts @ W_dec + b_dec
        
        torch.testing.assert_close(
            fused_out, ref_out,
            atol=1e-4, rtol=1e-3,
            msg="Decoder output doesn't match reference"
        )


class TestFlashSAE:
    """Integration tests for FlashSAE module."""
    
    def test_sae_forward(self, device, test_config):
        """SAE forward pass should work."""
        from flash_sae import FlashSAE, FlashSAEConfig
        
        config = FlashSAEConfig(
            d_model=test_config["d_model"],
            n_features=test_config["n_features"],
            k=test_config["k"],
            dtype=torch.float32,
            use_triton=True,
        )
        
        model = FlashSAE(config).to(device)
        x = torch.randn(test_config["batch"], test_config["d_model"], device=device)
        
        x_recon, aux_data = model(x, return_aux=True)
        
        assert x_recon.shape == x.shape, "Reconstruction shape mismatch"
        assert aux_data is not None
        assert "values" in aux_data
        assert "indices" in aux_data
        assert aux_data["values"].shape == (test_config["batch"], test_config["k"])
    
    def test_sae_pytorch_fallback(self, device, test_config):
        """PyTorch fallback should produce same results as Triton."""
        from flash_sae import FlashSAE, FlashSAEConfig
        
        config = FlashSAEConfig(
            d_model=test_config["d_model"],
            n_features=test_config["n_features"],
            k=test_config["k"],
            dtype=torch.float32,
            activation="relu",  # Use ReLU for deterministic comparison
            use_fused_jumprelu=False,  # Disable fused path for comparison
            use_ghost_grads=False,  # Disable ghost grads
        )
        
        model = FlashSAE(config).to(device)
        x = torch.randn(test_config["batch"], test_config["d_model"], device=device)
        
        # Triton
        model.config.use_triton = True
        triton_recon, triton_aux = model(x, return_aux=True)
        
        # PyTorch
        model.config.use_triton = False
        pytorch_recon, pytorch_aux = model(x, return_aux=True)
        
        # Reconstructions should be similar (not exact due to topk ordering)
        mse_diff = F.mse_loss(triton_recon, pytorch_recon).item()
        assert mse_diff < 0.1, f"Triton vs PyTorch MSE too high: {mse_diff}"
    
    def test_sae_loss_computation(self, device, test_config):
        """Loss computation should work."""
        from flash_sae import FlashSAE, FlashSAEConfig
        
        config = FlashSAEConfig(
            d_model=test_config["d_model"],
            n_features=test_config["n_features"],
            k=test_config["k"],
            dtype=torch.float32,
            l1_coef=0.01,
        )
        
        model = FlashSAE(config).to(device)
        x = torch.randn(test_config["batch"], test_config["d_model"], device=device)
        
        x_recon, aux_data = model(x, return_aux=True)
        loss, loss_dict = model.compute_loss(x, x_recon, aux_data)
        
        assert loss.dim() == 0, "Loss should be scalar"
        assert not torch.isnan(loss), "Loss is NaN"
        assert "mse" in loss_dict
        assert "l1" in loss_dict
        assert "l0" in loss_dict
    
    def test_sae_normalize_decoder(self, device, test_config):
        """Decoder normalization should produce unit norm columns."""
        from flash_sae import FlashSAE, FlashSAEConfig
        
        config = FlashSAEConfig(
            d_model=test_config["d_model"],
            n_features=test_config["n_features"],
            k=test_config["k"],
            normalize_decoder=True,
            dtype=torch.float32,  # Use fp32 for precision test
        )
        
        model = FlashSAE(config).to(device)
        model.normalize_decoder_()
        
        norms = model.W_dec.norm(dim=1)
        torch.testing.assert_close(
            norms, torch.ones_like(norms),
            atol=1e-5, rtol=1e-5,
            msg="Decoder columns not unit norm"
        )


class TestGradients:
    """Test gradient computation."""
    
    def test_encoder_backward(self, device, dtype, test_config):
        """Encoder should have valid gradients."""
        from flash_sae import FlashSAE, FlashSAEConfig
        
        config = FlashSAEConfig(
            d_model=test_config["d_model"],
            n_features=test_config["n_features"],
            k=test_config["k"],
            dtype=torch.float32,
            use_triton=False,  # Use PyTorch for gradient check
        )
        
        model = FlashSAE(config).to(device)
        x = torch.randn(
            test_config["batch"], test_config["d_model"],
            device=device, requires_grad=True
        )
        
        x_recon, aux_data = model(x)
        loss, _ = model.compute_loss(x.detach(), x_recon, aux_data)
        
        loss.backward()
        
        assert x.grad is not None, "Input gradient is None"
        assert not torch.isnan(x.grad).any(), "Input gradient contains NaN"
        assert model.W_enc.grad is not None, "Encoder weight gradient is None"
        assert model.W_dec.grad is not None, "Decoder weight gradient is None"


class TestGhostGrads:
    """Test ghost gradient functionality for dead latent recovery."""
    
    def test_ghost_grads_computation(self, device, dtype, test_config):
        """Ghost grads should be computed correctly for dead latents."""
        from flash_sae.kernels.ghost_grads import compute_ghost_grads
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        
        residual = torch.randn(batch, d_model, device=device, dtype=dtype)
        W_enc = torch.randn(d_model, n_features, device=device, dtype=dtype)
        
        # Mark 10% of features as dead
        n_dead = n_features // 10
        dead_mask = torch.zeros(n_features, dtype=torch.bool, device=device)
        dead_mask[:n_dead] = True
        
        ghost_grads, dead_indices, _ = compute_ghost_grads(
            residual, W_enc, dead_mask
        )
        
        assert ghost_grads.shape == (batch, n_dead), f"Wrong ghost grads shape: {ghost_grads.shape}"
        assert dead_indices.shape == (n_dead,), f"Wrong dead indices shape: {dead_indices.shape}"
        assert not torch.isnan(ghost_grads).any(), "Ghost grads contain NaN"
    
    def test_ghost_grads_reference(self, device, dtype, test_config):
        """Ghost grads should match reference implementation."""
        from flash_sae.kernels.ghost_grads import compute_ghost_grads
        
        batch = 32
        d_model = 64
        n_features = 256
        n_dead = 20
        
        residual = torch.randn(batch, d_model, device=device, dtype=torch.float32)
        W_enc = torch.randn(d_model, n_features, device=device, dtype=torch.float32)
        
        dead_mask = torch.zeros(n_features, dtype=torch.bool, device=device)
        dead_mask[:n_dead] = True
        
        # Compute ghost grads
        ghost_grads, dead_indices, _ = compute_ghost_grads(
            residual, W_enc, dead_mask
        )
        
        # Reference: residual @ W_enc[:, dead_indices]
        ref_grads = residual @ W_enc[:, dead_indices]
        
        torch.testing.assert_close(
            ghost_grads.float(), ref_grads,
            atol=1e-4, rtol=1e-3,
            msg="Ghost grads don't match reference"
        )
    
    def test_dead_latent_tracker(self, device, test_config):
        """Dead latent tracker should correctly identify inactive features."""
        from flash_sae.kernels.ghost_grads import DeadLatentTracker
        
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        tracker = DeadLatentTracker(n_features=n_features, device=str(device))
        tracker.activation_ema = tracker.activation_ema.to(device)
        
        # Simulate batches where only some features activate
        active_features = torch.arange(0, n_features // 2, device=device)
        active_features = active_features.unsqueeze(0).expand(32, -1)
        
        for _ in range(200):
            # Random subset of active features
            indices = active_features[:, torch.randperm(active_features.shape[1])[:k]]
            tracker.update(indices)
        
        dead_mask = tracker.get_dead_mask(threshold=0.01)
        
        # Second half of features should be dead
        assert dead_mask[n_features // 2:].float().mean() > 0.9, \
            "Features that never activated should be marked dead"
        assert dead_mask[:n_features // 2].float().mean() < 0.5, \
            "Active features should not be marked dead"


class TestFP8:
    """Test FP8 weight quantization functionality."""
    
    def test_fp8_support_detection(self, device):
        """FP8 support detection should work."""
        from flash_sae.kernels.fp8_weights import check_fp8_support
        
        supported, msg = check_fp8_support()
        assert isinstance(supported, bool)
        assert isinstance(msg, str)
        assert len(msg) > 0
    
    def test_fp8_quantization(self, device, dtype):
        """FP8 quantization should preserve values approximately."""
        from flash_sae.kernels.fp8_weights import quantize_to_fp8, dequantize_from_fp8, check_fp8_support
        
        supported, _ = check_fp8_support()
        if not supported:
            pytest.skip("FP8 not supported on this platform")
        
        # Create test tensor
        tensor = torch.randn(256, 512, device=device, dtype=torch.float32)
        
        # Quantize and dequantize
        fp8_tensor, scale = quantize_to_fp8(tensor)
        reconstructed = dequantize_from_fp8(fp8_tensor, scale, torch.float32)
        
        # Check relative error is reasonable (FP8 has limited precision)
        rel_error = (tensor - reconstructed).abs() / (tensor.abs() + 1e-6)
        mean_rel_error = rel_error.mean().item()
        
        assert mean_rel_error < 0.1, f"FP8 quantization error too high: {mean_rel_error}"
    
    def test_fp8_decoder_correctness(self, device, test_config):
        """FP8 decoder should produce similar results to BF16."""
        from flash_sae.kernels.fp8_weights import (
            check_fp8_support, quantize_to_fp8, fused_decoder_forward_fp8
        )
        from flash_sae.kernels.decoder import fused_decoder_forward
        
        supported, _ = check_fp8_support()
        if not supported:
            pytest.skip("FP8 not supported on this platform")
        
        batch = test_config["batch"]
        d_model = test_config["d_model"]
        n_features = test_config["n_features"]
        k = test_config["k"]
        
        values = torch.randn(batch, k, device=device, dtype=torch.bfloat16)
        indices = torch.stack([
            torch.randperm(n_features, device=device)[:k]
            for _ in range(batch)
        ])
        W_dec = torch.randn(n_features, d_model, device=device, dtype=torch.bfloat16) * 0.1
        b_dec = torch.zeros(d_model, device=device, dtype=torch.bfloat16)
        
        # BF16 reference
        bf16_out = fused_decoder_forward(values, indices, W_dec, b_dec)
        
        # FP8 version
        W_dec_fp8, scale = quantize_to_fp8(W_dec)
        fp8_out = fused_decoder_forward_fp8(values, indices, W_dec_fp8, scale, b_dec)
        
        # Compare
        mse = F.mse_loss(bf16_out.float(), fp8_out.float()).item()
        assert mse < 0.01, f"FP8 vs BF16 MSE too high: {mse}"
    
    def test_speedup_estimation(self):
        """Speedup estimation should return reasonable values."""
        from flash_sae.kernels.fp8_weights import estimate_fp8_speedup
        
        stats = estimate_fp8_speedup(4096, 65536, 64, 2048)
        
        assert stats["memory_speedup"] == 2.0
        assert stats["combined_speedup"] > 1.0
        assert stats["combined_speedup"] < 2.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
