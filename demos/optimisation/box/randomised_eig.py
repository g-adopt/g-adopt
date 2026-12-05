"""Randomised eigensolver for the generalised problem ``H v = lambda B v``.

``H`` is symmetric positive semi-definite (the Gauss-Newton Hessian of the box
problem), ``B`` symmetric positive definite (the metric A of the control). The method
is the double pass of Saibaba, Lee and Kitanidis (2016, Numer. Linear Algebra Appl.
23, 314-339), the ``doublePassG`` of hIPPYlib:

1. ``Ybar = H Omega`` for ``k`` test vectors (the first pass, ``k`` products);
2. ``Q = B^-1 Ybar R^-1`` with ``Q^T B Q = I`` (Cholesky QR, twice);
3. ``T = Q^T H Q`` (the second pass, ``k`` products) and ``T = U Lambda U^T``;
4. ``V = Q U``: B-orthonormal approximate eigenvectors, ``Lambda`` the Ritz values.

The first pass does not depend on ``B``, so one first pass serves several metrics.
The Ritz values are lower bounds of the true eigenvalues (Cauchy interlacing). The
residual ``rho_i = ||H v_i - lambda_i B v_i||_{B^-1} / lambda_i`` comes from ``H Q``
of the second pass, so it costs no product.

Vectors are numpy arrays of shape ``(n, k)``, one column per vector, holding the owned
entries of each rank. Primal vectors (``Omega``, ``Q``, ``V``) and dual vectors
(``Ybar``, ``H Q``) are both plain arrays; the pairing of a dual and a primal vector
is the sum of the products of their entries. Every pairing goes through ``_gram``,
which sums over the ranks with ``allreduce`` when one is given, so the same code runs
in parallel. Only the small ``k x k`` matrices are formed on every rank.
"""

import numpy as np


# The largest entry of ``Q^T B Q - I`` that ``cholqr2`` accepts.
ORTHOGONALITY_TOLERANCE = 1e-8


class CholeskyError(RuntimeError):
    """The Gram matrix of Cholesky QR is not positive definite in floating point."""


def _gram(X, Y, allreduce=None):
    """``X^T Y`` summed over the ranks."""
    G = X.T @ Y
    return allreduce(G) if allreduce is not None else G


def _cholesky_sweep(Q, apply_B, allreduce, shift=0.0, sweep=1):
    """One Cholesky QR sweep, ``Q R^-1`` with ``R^T R = Q^T B Q + shift I``."""
    G = _gram(Q, apply_B(Q), allreduce)
    G = 0.5 * (G + G.T) + shift * np.eye(G.shape[0])
    try:
        R = np.linalg.cholesky(G).T
    except np.linalg.LinAlgError as error:
        d = np.linalg.eigvalsh(G)
        raise CholeskyError(
            f"Cholesky QR sweep {sweep}: the Gram matrix Y^T B Y is not positive "
            f"definite (eigenvalues {d.min():.3e} to {d.max():.3e}); the test vectors "
            f"are close to linearly dependent, so use fewer of them") from error
    return np.linalg.solve(R.T, Q.T).T, G


def cholqr2(Y, apply_B, allreduce=None):
    """B-orthonormal basis of the columns of ``Y`` by Cholesky QR applied twice.

    One sweep squares the condition number of ``Y`` in the Gram matrix; the second
    sweep restores orthogonality to round-off when ``cond(Y)`` is below about 1e7. When
    the first Gram matrix has no Cholesky factor, a shifted sweep comes first (shifted
    CholeskyQR3, Fukaya et al. 2020, SIAM J. Sci. Comput. 42, A477), which handles
    ``cond(Y)`` up to about 1e15. Every sweep needs only Gram matrices, so the method
    stays usable in parallel.

    Args:
        Y: ``(n, k)`` primal vectors.
        apply_B: maps ``(n, k)`` primal vectors to ``B`` times them.
        allreduce: sums a small matrix over the ranks, or None in serial.

    Returns:
        ``Q``, ``(n, k)``, with ``Q^T B Q = I``.

    Raises:
        CholeskyError: when a sweep after the shift has no Cholesky factor, or when
            ``Q^T B Q`` is not the identity to ``ORTHOGONALITY_TOLERANCE``: the columns
            are linearly dependent.
    """
    Q = np.array(Y, dtype=float, copy=True)
    try:
        Q, _ = _cholesky_sweep(Q, apply_B, allreduce, sweep=1)
    except CholeskyError:
        G = _gram(Q, apply_B(Q), allreduce)
        n = allreduce(np.array([[Q.shape[0]]], dtype=float))[0, 0] if allreduce else Q.shape[0]
        k = Q.shape[1]
        # The shift of Fukaya et al. (their eq. 4.2) with ||Y||_B^2 = ||G||_2.
        shift = 11.0 * (n * k + k * (k + 1)) * np.finfo(float).eps * np.linalg.norm(G, 2)
        Q, _ = _cholesky_sweep(Q, apply_B, allreduce, shift=shift, sweep=0)
        Q, _ = _cholesky_sweep(Q, apply_B, allreduce, sweep=1)
    Q, _ = _cholesky_sweep(Q, apply_B, allreduce, sweep=2)
    defect = np.max(np.abs(_gram(Q, apply_B(Q), allreduce) - np.eye(Q.shape[1])))
    if not defect <= ORTHOGONALITY_TOLERANCE:
        raise CholeskyError(
            f"Cholesky QR: Q^T B Q differs from I by {defect:.3e} after the last sweep; "
            "the test vectors are linearly dependent, so use fewer of them")
    return Q


def double_pass(Ybar, apply_Binv, apply_B, apply_H, allreduce=None):
    """The second pass and the Ritz pairs.

    Args:
        Ybar: ``H Omega``, ``(n, k)`` dual vectors from the first pass.
        apply_Binv: maps dual vectors to ``B^-1`` times them (the Riesz map).
        apply_B: maps primal vectors to ``B`` times them.
        apply_H: maps primal vectors to ``H`` times them (``k`` products).

    Returns:
        dict with ``eigenvalues`` (decreasing), ``V`` (B-orthonormal Ritz vectors),
        ``Q``, ``HQ``, ``T`` (``Q^T H Q``, symmetrised), ``U`` and ``rho`` (the
        relative residual of each pair in the norm of ``B^-1``).
    """
    Q = cholqr2(apply_Binv(Ybar), apply_B, allreduce)
    HQ = np.asarray(apply_H(Q), dtype=float)
    T = _gram(Q, HQ, allreduce)
    T = 0.5 * (T + T.T)
    lam, U = np.linalg.eigh(T)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    V = Q @ U
    HV = HQ @ U
    R = HV - apply_B(V) * lam
    rnorm2 = np.diag(_gram(R, apply_Binv(R), allreduce))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.sqrt(np.maximum(rnorm2, 0.0)) / np.abs(lam)
    return {"eigenvalues": lam, "V": V, "Q": Q, "HQ": HQ, "T": T, "U": U, "rho": rho}


def single_pass(Ybar, Omega, Q, apply_B, allreduce=None):
    """Eigenvalue estimates from the first pass alone.

    ``H ~ B Q T Q^T B`` gives ``Omega^T H Q = (Omega^T B Q) T``, so
    ``T = (Omega^T B Q)^-1 (Ybar^T Q)``. No product of ``H``. A reading only: it is
    poor when ``Omega`` has weight on directions that ``Q`` does not resolve.

    Returns:
        The eigenvalues of the symmetrised ``T``, decreasing.
    """
    X = _gram(Omega, apply_B(Q), allreduce)
    W = _gram(Ybar, Q, allreduce)
    T = np.linalg.solve(X, W)
    return np.sort(np.linalg.eigvalsh(0.5 * (T + T.T)))[::-1]


def resolved_count(rho, tol):
    """The largest ``k`` such that ``rho_i <= tol`` for every ``i <= k``."""
    k = 0
    for value in rho:
        if not (value <= tol):
            break
        k += 1
    return k


def gaussian_duals(n, k, seed, fixed=None):
    """``k`` Gaussian dual vectors with zero entries on the ``fixed`` indices.

    The Riesz map of these is the set of test vectors ``Omega = A^-1 g``: smooth, with
    the covariance ``A^-1``, which weights the data-informed (smooth) directions more
    than nodal Gaussian vectors do (review of the plan, finding 3).
    """
    G = np.random.default_rng(seed).standard_normal((n, k))
    if fixed is not None and len(fixed):
        G[np.asarray(fixed), :] = 0.0
    return G
