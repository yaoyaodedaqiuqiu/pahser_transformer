"""Core tensor analysis: MPO decomposition and order parameter computation."""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional


def reshape_to_tensor(
    W: np.ndarray,
    shape_in: List[int],
    shape_out: List[int],
) -> np.ndarray:
    """Reshape a weight matrix W (d_out, d_in) into a higher-order tensor.

    The resulting tensor has shape (*shape_out, *shape_in), i.e. output indices
    come first, then input indices.  For MPO decomposition we will pair them as
    (out_0, in_0), (out_1, in_1), ...

    Args:
        W: 2-D weight matrix of shape (d_out, d_in).
        shape_in: factorization of d_in, e.g. [4, 4, 16] for 256.
        shape_out: factorization of d_out.

    Returns:
        Higher-order numpy array of shape (*shape_out, *shape_in).
    """
    d_out, d_in = W.shape
    assert np.prod(shape_in) == d_in, (
        f"shape_in {shape_in} product {np.prod(shape_in)} != d_in {d_in}"
    )
    assert np.prod(shape_out) == d_out, (
        f"shape_out {shape_out} product {np.prod(shape_out)} != d_out {d_out}"
    )
    assert len(shape_in) == len(shape_out), (
        "shape_in and shape_out must have the same number of factors"
    )
    # Reshape: (d_out, d_in) -> (o0, o1, ..., i0, i1, ...)
    T = W.reshape(list(shape_out) + list(shape_in))
    return T


def mpo_decomposition(
    T: np.ndarray,
    n_sites: Optional[int] = None,
    max_bond: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Decompose a higher-order tensor into MPO format via sequential SVD.

    The tensor T has shape (o0, o1, ..., o_{n-1}, i0, i1, ..., i_{n-1}).
    We pair indices as (o_k, i_k) for site k and sweep left to right,
    performing SVD at each bond.

    Args:
        T: Higher-order tensor with 2*n_sites indices.
        n_sites: Number of sites (pairs of in/out indices).
                 If None, inferred as ndim // 2.
        max_bond: If set, truncate singular values to this bond dimension.
                  Default None means no truncation.

    Returns:
        mpo_tensors: List of n tensors.
            - mpo_tensors[0] has shape (1, o0, i0, chi_1)
            - mpo_tensors[k] has shape (chi_k, o_k, i_k, chi_{k+1})
            - mpo_tensors[-1] has shape (chi_{n-1}, o_{n-1}, i_{n-1}, 1)
        singular_values: List of n-1 arrays, one per bond.
    """
    if n_sites is None:
        assert T.ndim % 2 == 0, f"Tensor ndim {T.ndim} must be even"
        n_sites = T.ndim // 2

    shape_out = T.shape[:n_sites]
    shape_in = T.shape[n_sites:]

    # Rearrange to interleaved order: (o0, i0, o1, i1, ..., o_{n-1}, i_{n-1})
    perm = []
    for k in range(n_sites):
        perm.append(k)              # o_k
        perm.append(n_sites + k)    # i_k
    T_interleaved = np.transpose(T, perm)

    # Now flatten into a matrix and sweep left-to-right
    # Current shape conceptually: (o0*i0, o1*i1, ..., o_{n-1}*i_{n-1})
    # We keep a "remaining" tensor and peel off one site at a time.

    mpo_tensors = []
    singular_values = []

    # Reshape to (1, o0*i0*o1*i1*...*o_{n-1}*i_{n-1})
    remaining = T_interleaved.reshape(1, -1)

    chi_left = 1
    for k in range(n_sites - 1):
        d_ok = shape_out[k]
        d_ik = shape_in[k]
        local_dim = d_ok * d_ik

        # remaining shape: (chi_left, local_dim * rest)
        remaining = remaining.reshape(chi_left * local_dim, -1)

        # SVD
        U, S, Vh = np.linalg.svd(remaining, full_matrices=False)

        # Record full singular values before any truncation
        singular_values.append(S.copy())

        # Truncation
        if max_bond is not None and len(S) > max_bond:
            chi_new = max_bond
        else:
            chi_new = len(S)

        U = U[:, :chi_new]
        S = S[:chi_new]
        Vh = Vh[:chi_new, :]

        # MPO tensor for site k: (chi_left, o_k, i_k, chi_new)
        mpo_k = U.reshape(chi_left, d_ok, d_ik, chi_new)
        mpo_tensors.append(mpo_k)

        # Absorb S into Vh for next iteration
        remaining = np.diag(S) @ Vh
        chi_left = chi_new

    # Last site
    d_on = shape_out[-1]
    d_in_ = shape_in[-1]
    mpo_last = remaining.reshape(chi_left, d_on, d_in_, 1)
    mpo_tensors.append(mpo_last)

    return mpo_tensors, singular_values


def reconstruct_from_mpo(
    mpo_tensors: List[np.ndarray],
) -> np.ndarray:
    """Reconstruct the original higher-order tensor from MPO tensors.

    Args:
        mpo_tensors: List of MPO tensors from mpo_decomposition.

    Returns:
        Reconstructed tensor in the original shape (o0, ..., o_{n-1}, i0, ..., i_{n-1}).
    """
    n_sites = len(mpo_tensors)

    # Contract the MPO chain: result shape (1, o0, i0, o1, i1, ..., o_{n-1}, i_{n-1}, 1)
    result = mpo_tensors[0]  # (1, o0, i0, chi_1)
    for k in range(1, n_sites):
        # result: (..., chi_k)
        # mpo_tensors[k]: (chi_k, o_k, i_k, chi_{k+1})
        result = np.tensordot(result, mpo_tensors[k], axes=([-1], [0]))

    # result shape: (1, o0, i0, o1, i1, ..., o_{n-1}, i_{n-1}, 1)
    # Remove dummy bond dimensions
    result = result.squeeze(axis=0).squeeze(axis=-1)
    # Now shape: (o0, i0, o1, i1, ..., o_{n-1}, i_{n-1})

    # Rearrange back to (o0, o1, ..., o_{n-1}, i0, i1, ..., i_{n-1})
    # Current indices: 0=o0, 1=i0, 2=o1, 3=i1, ...
    perm_back = []
    for k in range(n_sites):
        perm_back.append(2 * k)      # o_k
    for k in range(n_sites):
        perm_back.append(2 * k + 1)  # i_k
    result = np.transpose(result, perm_back)

    return result


def compute_bond_metrics(
    singular_values_list: List[np.ndarray],
) -> List[Dict[str, float]]:
    """Compute order parameters for each bond from singular value spectra.

    Args:
        singular_values_list: List of singular value arrays, one per bond.

    Returns:
        List of dicts, one per bond, each containing:
            - bond_entropy: S = -sum(p_i * log(p_i))
            - effective_bond_dim: chi_eff = exp(S)
            - spectral_gap: sigma_1 / sigma_2
            - top_k_concentration: dict with k -> fraction for k in [1, 5, 10, 20]
            - full_bond_dim: total number of singular values
    """
    metrics_list = []
    for sv in singular_values_list:
        sv = np.array(sv, dtype=np.float64)
        # Remove numerical zeros
        sv = sv[sv > 1e-15]

        if len(sv) == 0:
            metrics_list.append({
                "bond_entropy": 0.0,
                "effective_bond_dim": 1.0,
                "spectral_gap": float("inf"),
                "top_k_concentration": {1: 1.0, 5: 1.0, 10: 1.0, 20: 1.0},
                "full_bond_dim": 0,
            })
            continue

        # Probabilities from squared singular values
        sv_sq = sv ** 2
        total = sv_sq.sum()
        p = sv_sq / total

        # Bond entropy
        log_p = np.log(p + 1e-30)  # avoid log(0)
        entropy = -np.sum(p * log_p)

        # Effective bond dimension
        chi_eff = np.exp(entropy)

        # Spectral gap: ratio of largest to second largest
        sorted_sv = np.sort(sv)[::-1]
        if len(sorted_sv) >= 2:
            spectral_gap = float(sorted_sv[0] / sorted_sv[1])
        else:
            spectral_gap = float("inf")

        # Top-k concentration
        sorted_sq = np.sort(sv_sq)[::-1]
        top_k_conc = {}
        for k in [1, 5, 10, 20]:
            k_actual = min(k, len(sorted_sq))
            top_k_conc[k] = float(sorted_sq[:k_actual].sum() / total)

        metrics_list.append({
            "bond_entropy": float(entropy),
            "effective_bond_dim": float(chi_eff),
            "spectral_gap": spectral_gap,
            "top_k_concentration": top_k_conc,
            "full_bond_dim": len(sv),
        })

    return metrics_list


def analyze_layer(
    W: torch.Tensor,
    shape_in: List[int],
    shape_out: List[int],
) -> Dict:
    """Full analysis pipeline for a single weight matrix.

    Args:
        W: PyTorch weight tensor of shape (d_out, d_in).
        shape_in: factorization of d_in.
        shape_out: factorization of d_out.

    Returns:
        Dict with keys:
            - bond_metrics: list of per-bond metric dicts
            - singular_values: list of per-bond singular value arrays
            - mpo_bond_dims: list of bond dimensions (chi values)
    """
    W_np = W.detach().cpu().numpy().astype(np.float64)

    # === Matrix-level SVD analysis ===
    matrix_sv = np.linalg.svd(W_np, compute_uv=False)
    matrix_sv_sq = matrix_sv ** 2
    matrix_total = matrix_sv_sq.sum()
    matrix_p = matrix_sv_sq / matrix_total
    matrix_entropy = -np.sum(matrix_p * np.log(matrix_p + 1e-30))
    matrix_stable_rank = float(np.sum(matrix_sv ** 2) / (matrix_sv[0] ** 2))
    matrix_effective_rank = float(np.exp(matrix_entropy))

    # === Tensor-level MPO analysis ===
    T = reshape_to_tensor(W_np, shape_in, shape_out)
    mpo_tensors, sv_list = mpo_decomposition(T)
    bond_metrics = compute_bond_metrics(sv_list)
    bond_dims = [t.shape[-1] for t in mpo_tensors[:-1]]

    return {
        "bond_metrics": bond_metrics,
        "singular_values": [sv.tolist() for sv in sv_list],
        "mpo_bond_dims": bond_dims,
        # Matrix-level metrics for comparison
        "matrix_effective_rank": matrix_effective_rank,
        "matrix_stable_rank": matrix_stable_rank,
        "matrix_entropy": float(matrix_entropy),
        "matrix_singular_values_top50": matrix_sv[:50].tolist(),
    }
