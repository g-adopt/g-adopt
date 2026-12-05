"""Tests of ``randomised_eig.py`` on dense pairs with known spectra (numpy and scipy only).

The model pair follows the review of the plan (finding 3): ``B`` a 1-D Helmholtz
matrix ``M + L^2 K``, the eigenvectors of ``H`` the generalised Laplace modes of
``(K, B)`` ordered from smooth to rough, and the eigenvalues ``1.29e5`` and then
``4332 (i/2)^-1.84``, fitted to the Ritz values of the first long Gauss-Newton solve of
the path-study run G-L22.
"""

import numpy as np
import pytest
import scipy.linalg

from randomised_eig import (CholeskyError, cholqr2, double_pass, gaussian_duals,
                            resolved_count, single_pass)

N = 255
SEED = 20261205


def helmholtz(n, length):
    """``M + L^2 K`` of linear elements on a uniform 1-D mesh with zero end values."""
    h = 1.0 / (n + 1)
    M = scipy.linalg.toeplitz(np.r_[4.0, 1.0, np.zeros(n - 2)]) * h / 6.0
    K = scipy.linalg.toeplitz(np.r_[2.0, -1.0, np.zeros(n - 2)]) / h
    return M + length ** 2 * K, K


def power_law(n):
    """The model spectrum, decreasing."""
    i = np.arange(1, n + 1, dtype=float)
    lam = 4332.0 * (i / 2.0) ** -1.84
    lam[0] = 1.29e5
    return lam


def model_pair(n=N, length=0.2207):
    """``(H, B, true eigenvalues)`` with ``H = B V diag(lam) V^T B``."""
    B, K = helmholtz(n, length)
    _, V = scipy.linalg.eigh(K, B)  # B-orthonormal, smooth first
    lam = power_law(n)
    H = B @ V @ np.diag(lam) @ V.T @ B
    return 0.5 * (H + H.T), B, lam


def operators(H, B):
    """The three callables of ``double_pass``."""
    Binv = np.linalg.inv(B)
    return (lambda X: Binv @ X), (lambda X: B @ X), (lambda X: H @ X)


def run(H, B, k, smooth=True, seed=SEED):
    apply_Binv, apply_B, apply_H = operators(H, B)
    G = gaussian_duals(B.shape[0], k, seed)
    Omega = apply_Binv(G) if smooth else G
    Ybar = apply_H(Omega)
    out = double_pass(Ybar, apply_Binv, apply_B, apply_H)
    out["single"] = single_pass(Ybar, Omega, out["Q"], apply_B)
    return out


def test_full_rank_gives_every_eigenvalue():
    H, B, lam = model_pair()
    out = run(H, B, N)
    err = np.abs(out["eigenvalues"] - lam) / lam
    assert err.max() < 1e-8


def test_full_rank_single_pass_is_exact():
    H, B, lam = model_pair()
    out = run(H, B, N)
    assert np.max(np.abs(out["single"] - lam) / lam) < 1e-6


def test_ritz_vectors_are_b_orthonormal():
    H, B, _ = model_pair()
    out = run(H, B, 30)
    V = out["V"]
    assert np.max(np.abs(V.T @ B @ V - np.eye(30))) < 1e-10


@pytest.mark.parametrize("tol", [0.05, 0.1, 0.2])
def test_resolved_indices_are_accurate_and_below_the_truth(tol):
    """With 30 smooth test vectors, every index up to ``k_res`` is within 10 percent."""
    H, B, lam = model_pair()
    out = run(H, B, 30)
    k = resolved_count(out["rho"], tol)
    assert k >= 5
    ritz = out["eigenvalues"][:k]
    assert np.all(np.abs(ritz - lam[:k]) / lam[:k] < 0.1)
    assert np.all(ritz <= lam[:k] * (1 + 1e-12))


def test_all_ritz_values_are_lower_bounds():
    H, B, lam = model_pair()
    out = run(H, B, 30)
    assert np.all(out["eigenvalues"] <= lam[:30] * (1 + 1e-12))


def test_residual_is_zero_for_exact_pairs():
    H, B, _ = model_pair()
    out = run(H, B, N)
    assert np.max(out["rho"][:200]) < 1e-6


def test_smooth_test_vectors_resolve_more_than_nodal_ones():
    """The point of review finding 3: ``A^-1 g`` against ``g`` at the same seed."""
    H, B, _ = model_pair()
    smooth = resolved_count(run(H, B, 80, smooth=True)["rho"], 0.1)
    nodal = resolved_count(run(H, B, 80, smooth=False)["rho"], 0.1)
    assert smooth >= nodal
    assert smooth >= 20


def test_first_pass_is_shared_between_metrics():
    """One ``H Omega`` serves two metrics; each gives its own correct spectrum."""
    B1, K = helmholtz(N, 0.1)
    B2, _ = helmholtz(N, 0.5)
    _, V = scipy.linalg.eigh(K, B2)
    lam = power_law(N)
    H = B2 @ V @ np.diag(lam) @ V.T @ B2
    H = 0.5 * (H + H.T)
    Omega = np.linalg.solve(B2, gaussian_duals(N, N, SEED))
    Ybar = H @ Omega
    for B in (B1, B2):
        apply_Binv, apply_B, apply_H = operators(H, B)
        out = double_pass(Ybar, apply_Binv, apply_B, apply_H)
        truth = np.sort(scipy.linalg.eigh(H, B, eigvals_only=True))[::-1]
        assert np.max(np.abs(out["eigenvalues"][:50] - truth[:50]) / truth[:50]) < 1e-8


def test_cholqr2_at_condition_1e7():
    rng = np.random.default_rng(1)
    B, _ = helmholtz(200, 0.2)
    U, _ = np.linalg.qr(rng.standard_normal((200, 40)))
    W, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    Y = U @ np.diag(np.logspace(0, -7, 40)) @ W
    Q = cholqr2(Y, lambda X: B @ X)
    assert np.max(np.abs(Q.T @ B @ Q - np.eye(40))) < 1e-12


def test_cholqr2_at_condition_1e12_uses_the_shifted_sweep():
    rng = np.random.default_rng(3)
    B, _ = helmholtz(200, 0.2)
    U, _ = np.linalg.qr(rng.standard_normal((200, 40)))
    W, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    Y = U @ np.diag(np.logspace(0, -12, 40)) @ W
    Q = cholqr2(Y, lambda X: B @ X)
    assert np.max(np.abs(Q.T @ B @ Q - np.eye(40))) < 1e-12


def test_cholqr2_fails_with_a_clear_error():
    """A metric that is not positive definite has no Cholesky factor, even shifted."""
    rng = np.random.default_rng(2)
    Y = rng.standard_normal((100, 10))
    with pytest.raises(CholeskyError, match="not positive definite"):
        cholqr2(Y, lambda X: -X)


def test_allreduce_over_two_blocks_equals_serial():
    """The Gram matrices summed over two row blocks give the serial result."""
    H, B, _ = model_pair(n=64)
    apply_Binv, apply_B, apply_H = operators(H, B)
    Omega = apply_Binv(gaussian_duals(64, 10, SEED))
    Ybar = apply_H(Omega)
    serial = double_pass(Ybar, apply_Binv, apply_B, apply_H)
    calls = []

    def allreduce(G):
        calls.append(G.shape)
        return G
    again = double_pass(Ybar, apply_Binv, apply_B, apply_H, allreduce=allreduce)
    assert calls
    assert np.array_equal(serial["eigenvalues"], again["eigenvalues"])


def test_resolved_count_edges():
    assert resolved_count([0.01, 0.02, 0.5, 0.01], 0.1) == 2
    assert resolved_count([0.5], 0.1) == 0
    assert resolved_count([], 0.1) == 0
    assert resolved_count([0.01, float("nan")], 0.1) == 1


def test_gaussian_duals_zero_on_fixed_rows():
    G = gaussian_duals(10, 3, SEED, fixed=[0, 9])
    assert np.all(G[[0, 9]] == 0.0)
    assert np.array_equal(G, gaussian_duals(10, 3, SEED, fixed=[0, 9]))
