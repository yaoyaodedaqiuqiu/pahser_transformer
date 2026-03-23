"""Unit tests for tensor_analysis.py — MPO decomposition correctness."""

import numpy as np
import torch
import pytest
from tensor_analysis import (
    reshape_to_tensor,
    mpo_decomposition,
    reconstruct_from_mpo,
    compute_bond_metrics,
    analyze_layer,
)


class TestReshapeToTensor:
    def test_basic_reshape(self):
        W = np.random.randn(256, 256)
        T = reshape_to_tensor(W, [4, 4, 16], [4, 4, 16])
        assert T.shape == (4, 4, 16, 4, 4, 16)

    def test_asymmetric_reshape(self):
        W = np.random.randn(1024, 256)
        T = reshape_to_tensor(W, [4, 4, 16], [4, 16, 16])
        assert T.shape == (4, 16, 16, 4, 4, 16)

    def test_invalid_shape_raises(self):
        W = np.random.randn(256, 256)
        with pytest.raises(AssertionError):
            reshape_to_tensor(W, [4, 4, 15], [4, 4, 16])  # 4*4*15 != 256

    def test_mismatched_lengths_raises(self):
        W = np.random.randn(256, 256)
        with pytest.raises(AssertionError):
            reshape_to_tensor(W, [4, 64], [4, 4, 16])  # different # of factors


class TestMPODecomposition:
    def test_reconstruction_small(self):
        """MPO decomposition + reconstruction should recover the original tensor."""
        np.random.seed(42)
        shape_out = [3, 4, 5]
        shape_in = [3, 4, 5]
        T = np.random.randn(*shape_out, *shape_in)

        mpo_tensors, sv_list = mpo_decomposition(T)

        assert len(mpo_tensors) == 3
        assert len(sv_list) == 2

        # Check MPO tensor shapes
        assert mpo_tensors[0].shape[0] == 1   # left bond = 1
        assert mpo_tensors[-1].shape[-1] == 1  # right bond = 1

        T_recon = reconstruct_from_mpo(mpo_tensors)
        assert T_recon.shape == T.shape
        np.testing.assert_allclose(T_recon, T, atol=1e-10)

    def test_reconstruction_256x256(self):
        """Test with realistic d_model=256 dimensions."""
        np.random.seed(123)
        W = np.random.randn(256, 256)
        T = reshape_to_tensor(W, [4, 4, 16], [4, 4, 16])

        mpo_tensors, sv_list = mpo_decomposition(T)
        T_recon = reconstruct_from_mpo(mpo_tensors)

        np.testing.assert_allclose(T_recon, T, atol=1e-8)

    def test_reconstruction_1024x256(self):
        """Test with FFN1 dimensions: (1024, 256)."""
        np.random.seed(456)
        W = np.random.randn(1024, 256)
        T = reshape_to_tensor(W, [4, 4, 16], [4, 16, 16])

        mpo_tensors, sv_list = mpo_decomposition(T)
        T_recon = reconstruct_from_mpo(mpo_tensors)

        np.testing.assert_allclose(T_recon, T, atol=1e-8)

    def test_reconstruction_256x1024(self):
        """Test with FFN2 dimensions: (256, 1024)."""
        np.random.seed(789)
        W = np.random.randn(256, 1024)
        T = reshape_to_tensor(W, [4, 16, 16], [4, 4, 16])

        mpo_tensors, sv_list = mpo_decomposition(T)
        T_recon = reconstruct_from_mpo(mpo_tensors)

        np.testing.assert_allclose(T_recon, T, atol=1e-8)

    def test_singular_values_are_sorted(self):
        """Singular values should be in descending order."""
        np.random.seed(42)
        T = np.random.randn(3, 4, 5, 3, 4, 5)
        _, sv_list = mpo_decomposition(T)
        for sv in sv_list:
            diffs = np.diff(sv)
            assert np.all(diffs <= 1e-12), "SVs not sorted descending"

    def test_truncated_reconstruction(self):
        """Truncated MPO should have bounded error."""
        np.random.seed(42)
        T = np.random.randn(4, 4, 16, 4, 4, 16)
        mpo_full, _ = mpo_decomposition(T)
        T_full = reconstruct_from_mpo(mpo_full)
        np.testing.assert_allclose(T_full, T, atol=1e-8)

        # Truncated version
        mpo_trunc, _ = mpo_decomposition(T, max_bond=8)
        T_trunc = reconstruct_from_mpo(mpo_trunc)
        # Should have some error but not be wildly off
        rel_error = np.linalg.norm(T_trunc - T) / np.linalg.norm(T)
        assert rel_error < 1.0, f"Truncation error too large: {rel_error}"
        # Bond dims should be capped
        for t in mpo_trunc:
            assert t.shape[0] <= 8 or t.shape[0] == 1
            assert t.shape[-1] <= 8 or t.shape[-1] == 1


class TestBondMetrics:
    def test_uniform_singular_values(self):
        """Uniform SVs should give maximum entropy."""
        n = 16
        sv = np.ones(n)
        metrics = compute_bond_metrics([sv])[0]
        expected_entropy = np.log(n)
        np.testing.assert_allclose(metrics["bond_entropy"], expected_entropy, atol=1e-10)
        np.testing.assert_allclose(metrics["effective_bond_dim"], n, atol=1e-6)

    def test_single_dominant_sv(self):
        """One dominant SV should give near-zero entropy."""
        sv = np.array([1e6, 1e-10, 1e-10, 1e-10])
        metrics = compute_bond_metrics([sv])[0]
        assert metrics["bond_entropy"] < 0.01
        assert metrics["effective_bond_dim"] < 1.1
        assert metrics["spectral_gap"] > 1e10

    def test_spectral_gap(self):
        sv = np.array([10.0, 5.0, 2.0, 1.0])
        metrics = compute_bond_metrics([sv])[0]
        np.testing.assert_allclose(metrics["spectral_gap"], 2.0)

    def test_top_k_concentration(self):
        sv = np.array([10.0, 5.0, 2.0, 1.0])
        metrics = compute_bond_metrics([sv])[0]
        total_sq = 100 + 25 + 4 + 1  # 130
        np.testing.assert_allclose(metrics["top_k_concentration"][1], 100 / 130)
        np.testing.assert_allclose(metrics["top_k_concentration"][5], 1.0)  # only 4 SVs


class TestAnalyzeLayer:
    def test_full_pipeline(self):
        """End-to-end test with a PyTorch weight matrix."""
        torch.manual_seed(42)
        W = torch.randn(256, 256)
        result = analyze_layer(W, [4, 4, 16], [4, 4, 16])

        assert "bond_metrics" in result
        assert "singular_values" in result
        assert "mpo_bond_dims" in result

        # 3 sites -> 2 bonds
        assert len(result["bond_metrics"]) == 2
        assert len(result["singular_values"]) == 2
        assert len(result["mpo_bond_dims"]) == 2

        for bm in result["bond_metrics"]:
            assert "bond_entropy" in bm
            assert "effective_bond_dim" in bm
            assert "spectral_gap" in bm
            assert "top_k_concentration" in bm
            assert bm["bond_entropy"] >= 0
            assert bm["effective_bond_dim"] >= 1.0

    def test_ffn1_dimensions(self):
        """Test with FFN1 weight shape (1024, 256)."""
        torch.manual_seed(42)
        W = torch.randn(1024, 256)
        result = analyze_layer(W, [4, 4, 16], [4, 16, 16])
        assert len(result["bond_metrics"]) == 2

    def test_ffn2_dimensions(self):
        """Test with FFN2 weight shape (256, 1024)."""
        torch.manual_seed(42)
        W = torch.randn(256, 1024)
        result = analyze_layer(W, [4, 16, 16], [4, 4, 16])
        assert len(result["bond_metrics"]) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
