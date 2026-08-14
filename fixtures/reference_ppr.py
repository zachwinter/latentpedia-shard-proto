"""Monolithic scipy personalized PageRank -- the fixture ground truth.

Formula is CONTRACT.md verbatim:

    x_0     = e_S
    x_{k+1} = d * (A D^-1) x_k + (1 - d) * e_S

A is the simple undirected projection (symmetric, no parallel edges), D the GLOBAL
degree.  Zero-degree columns contribute nothing -- mass leaks, there is NO sink
redistribution.  Iterate until  ||x_{k+1} - x_k||_2 < 1e-9.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

DAMPING = 0.85
TOL = 1e-9


def build_adjacency(n: int, edges: np.ndarray) -> sp.csr_matrix:
    """Simple undirected projection, per CONTRACT "Graph semantics".

    Symmetrize (A + A.T), coalesce parallel edges and reciprocal pairs, and keep a
    self-loop as a SINGLE entry (so it adds 1 to the node's degree).  The fixtures
    carry no self-loops, but the rule is implemented rather than assumed away.
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    A = sp.coo_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)), shape=(n, n)
    ).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0  # every surviving entry (self-loops included) counts exactly once
    return A


def ppr(
    A: sp.csr_matrix,
    sources: list[int],
    damping: float = DAMPING,
    tol: float = TOL,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, int]:
    n = A.shape[0]
    degree = np.asarray(A.sum(axis=1)).ravel()
    dinv = np.zeros(n, dtype=np.float64)
    nz = degree > 0
    dinv[nz] = 1.0 / degree[nz]

    e = np.zeros(n, dtype=np.float64)
    e[np.asarray(sources, dtype=np.int64)] = 1.0 / len(sources)

    x = e.copy()
    for k in range(1, max_iter + 1):
        x_new = damping * (A @ (x * dinv)) + (1.0 - damping) * e
        delta = float(np.linalg.norm(x_new - x))
        x = x_new
        if delta < tol:
            return x, k
    raise RuntimeError(f"PPR did not converge in {max_iter} iterations")


def ppr_exact(A: sp.csr_matrix, sources: list[int], damping: float = DAMPING) -> np.ndarray:
    """Convergence-free cross-check of `ppr`.

    Small graphs: direct solve of (I - d A D^-1) x = (1-d) e_S.
    Large graphs: the same power iteration driven to machine-precision tolerance
    (a sparse direct solve on the 10k fixture suffers catastrophic LU fill-in).
    """
    n = A.shape[0]
    degree = np.asarray(A.sum(axis=1)).ravel()
    dinv = np.zeros(n, dtype=np.float64)
    nz = degree > 0
    dinv[nz] = 1.0 / degree[nz]
    e = np.zeros(n, dtype=np.float64)
    e[np.asarray(sources, dtype=np.int64)] = 1.0 / len(sources)

    if n <= 2000:
        import numpy.linalg as npl

        M = np.eye(n) - damping * (A.toarray() * dinv[None, :])
        return npl.solve(M, (1.0 - damping) * e)

    x = e.copy()
    for _ in range(20_000):
        x_new = damping * (A @ (x * dinv)) + (1.0 - damping) * e
        if np.abs(x_new - x).max() < 1e-16:
            return x_new
        x = x_new
    return x
