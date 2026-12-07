"""The ROL scale of the initial BFGS matrix and two forms of the BFGS inverse (numpy only).

Part 5, item B2 (NOTES/team/next-ideas/PLAN-5.md section 8.3): BQNKLS with
``J0 = gamma_k A``, ``gamma_k = (y^T A^-1 y) / (s^T y)`` of the newest pair. ROL rescales
its L-BFGS initial matrix in the same way, in the metric of the vector, so sigma cancels.
``optimisers.J0Rescale`` uses ``rol_gamma``; the two inverse forms are the reference of
the tests (the compact form of Byrd, Nocedal and Schnabel 1994 against the two-loop
recursion).
"""

import numpy as np


def rol_gamma(s, y, a_inv_y):
    """``(gamma, s^T y)`` with ``gamma = (y^T A^-1 y) / (s^T y)``; gamma is None when
    ``s^T y <= 0`` (the caller keeps its scale)."""
    sy = float(np.dot(s, y))
    if not sy > 0.0:
        return None, sy
    return float(np.dot(y, a_inv_y)) / sy, sy


def two_loop(g, pairs, h0):
    """``H g`` of the L-BFGS inverse with initial inverse ``h0`` (a callable) and the
    pairs ``[(s, y), ...]``, oldest first."""
    q = np.array(g, dtype=float)
    alphas = []
    for s, y in reversed(pairs):
        rho = 1.0 / np.dot(y, s)
        alpha = rho * np.dot(s, q)
        q -= alpha * y
        alphas.append((rho, alpha))
    r = h0(q)
    for (s, y), (rho, alpha) in zip(pairs, reversed(alphas)):
        beta = rho * np.dot(y, r)
        r += s * (alpha - beta)
    return r


def compact_inverse(pairs, h0_matrix):
    """The dense BFGS inverse of the compact representation with initial inverse
    ``h0_matrix`` (Byrd, Nocedal and Schnabel 1994, eq. 2.6)."""
    S = np.column_stack([s for s, _ in pairs])
    Y = np.column_stack([y for _, y in pairs])
    SY = S.T @ Y
    R = np.triu(SY)
    D = np.diag(np.diag(SY))
    Rinv = np.linalg.inv(R)
    H0Y = h0_matrix @ Y
    W = np.hstack([S, H0Y])
    top = np.hstack([Rinv.T @ (D + Y.T @ H0Y) @ Rinv, -Rinv.T])
    bottom = np.hstack([-Rinv, np.zeros_like(R)])
    return h0_matrix + W @ np.vstack([top, bottom]) @ W.T
