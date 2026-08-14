#!/usr/bin/env python
"""Lane C: independent monolithic PPR reference (scipy), straight from CONTRACT.md.

This is the transcription check.  Lane B implements the same formula distributed;
this file implements it centrally from the contract text alone, so that if the
contract's formula is a bad transcription of what GDS_PPR actually computes, we
find out here rather than blaming the sharding.

CONTRACT formula:
    damping d = 0.85, teleport e_S uniform over the source set S
    x_0     = e_S
    x_{k+1} = d * (A D^{-1}) x_k + (1 - d) * e_S
    D       = GLOBAL degree; zero-degree columns contribute nothing (mass leaks,
              NO sink redistribution)
    stop when || x_{k+1} - x_k ||_2 < 1e-9

Graph semantics: simple undirected projection -- symmetrize, coalesce parallel /
reciprocal edges, self-loop is a single entry.

Self-test: the 8-node two-cliques fixture from ladybug's gds_ppr.test
(GDSPprTrustClosure), whose GDS_PPR('GT', [0]) expectations are hard-coded below.

    python bench/ppr_reference.py            # runs the self-test
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import scipy.sparse as sp

DAMPING = 0.85
TOL = 1e-9
MAX_ITER = 10_000

# ladybug extension/algo/test/test_files/gds_ppr.test :: GDSPprTrustClosure
# CALL GDS_PPR('GT', [0]) -- node.id order 0..7, as printed by the test (6dp).
GDS_TWO_CLIQUES_EXPECTED = [
    0.288406,
    0.171523,
    0.171523,
    0.193927,
    0.070664,
    0.034653,
    0.034653,
    0.034653,
]

# The same call re-run through the shell with `cast(rank * 1e15 AS INT64)` to
# recover the digits the 6dp printer throws away.  Two runs:
#
#   DEFAULT  -- GDS_PPR('GT', [0])                          tolerance = 1e-8 (GDS default)
#   TIGHT    -- GDS_PPR('GT', [0], tolerance := 1e-12)
#
# They differ in the 7th decimal: at 1e-8 GDS is still ~1e-7 short of the fixed
# point.  That is what makes nodes 1/2 print as 0.171523 in the test file
# (0.1715225543 rounds up) while the converged value is 0.1715224623 (rounds
# down to 0.171522).  The test expectations are therefore expectations about a
# *truncated iteration*, not about the fixed point.
GDS_TWO_CLIQUES_DEFAULT_TOL = [
    0.288405671140621,
    0.171522554257504,
    0.171522554257504,
    0.193927220706798,
    0.070664218981918,
    0.034652593551885,
    0.034652593551885,
    0.034652593551885,
]
GDS_TWO_CLIQUES_TIGHT_TOL = [
    0.288405579163122,
    0.171522462280005,
    0.171522462280005,
    0.193927139784679,
    0.070664299904037,
    0.034652685529384,
    0.034652685529384,
    0.034652685529384,
]

# Same fixture's edge list (directed as written in the test; symmetrized below).
TWO_CLIQUES_EDGES = [
    (0, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 3),  # clique A
    (4, 5),
    (4, 6),
    (5, 6),
    (4, 7),
    (5, 7),
    (6, 7),  # clique B
    (3, 4),  # bridge
]


def simple_undirected(n: int, edges) -> sp.csr_matrix:
    """A + A.T, coalesced to a 0/1 simple undirected adjacency (self-loop = one entry)."""
    if len(edges) == 0:
        return sp.csr_matrix((n, n), dtype=np.float64)
    rows, cols = zip(*edges)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    both_r = np.concatenate([rows, cols])
    both_c = np.concatenate([cols, rows])
    a = sp.coo_matrix(
        (np.ones(both_r.size, dtype=np.float64), (both_r, both_c)), shape=(n, n)
    ).tocsr()
    a.data[:] = 1.0  # coalesce duplicates / reciprocal pairs to a single entry
    a.sum_duplicates()
    a.data[:] = 1.0
    return a


def monolithic_ppr(
    adj: sp.csr_matrix,
    sources,
    damping: float = DAMPING,
    tol: float = TOL,
    max_iter: int = MAX_ITER,
):
    """CONTRACT PPR.  Returns (scores, iterations)."""
    n = adj.shape[0]
    sources = list(sources)
    if not sources:
        raise ValueError("PPR requires at least one source node")

    degree = np.asarray(adj.sum(axis=1)).ravel()  # symmetric: row sum == col sum
    inv_deg = np.zeros(n, dtype=np.float64)
    nz = degree > 0
    inv_deg[nz] = 1.0 / degree[nz]  # zero-degree columns contribute nothing

    teleport = np.zeros(n, dtype=np.float64)
    teleport[sources] = 1.0 / len(sources)

    x = teleport.copy()
    for it in range(1, max_iter + 1):
        # A D^{-1} x  ==  A @ (x / degree)
        nxt = damping * (adj @ (x * inv_deg)) + (1.0 - damping) * teleport
        delta = np.linalg.norm(nxt - x)
        x = nxt
        if delta < tol:
            return x, it
    raise RuntimeError(f"PPR did not converge in {max_iter} iterations")


def two_cliques_self_test(verbose: bool = True) -> dict:
    """Validate the CONTRACT's formula transcription against real GDS output.

    The verdict is taken against the TIGHT-tolerance GDS run, because that is the
    only apples-to-apples comparison: our reference iterates to 1e-9, so it must
    be compared to a GDS run that also reached the fixed point.  The
    default-tolerance and printed-6dp columns are reported for context.
    """
    adj = simple_undirected(8, TWO_CLIQUES_EDGES)
    scores, iters = monolithic_ppr(adj, [0])

    tight = np.array(GDS_TWO_CLIQUES_TIGHT_TOL)
    default = np.array(GDS_TWO_CLIQUES_DEFAULT_TOL)
    printed = np.array(GDS_TWO_CLIQUES_EXPECTED)

    d_tight = np.abs(scores - tight)
    d_default = np.abs(scores - default)
    match_6dp_tight = bool(np.all(np.round(scores, 6) == np.round(tight, 6)))
    match_6dp_printed = bool(np.all(np.round(scores, 6) == printed))

    report = {
        "fixture": "two_cliques_8node (ladybug GDSPprTrustClosure)",
        "sources": [0],
        "damping": DAMPING,
        "tolerance": TOL,
        "iterations": iters,
        "degrees": np.asarray(adj.sum(axis=1)).ravel().astype(int).tolist(),
        "scipy": scores.tolist(),
        "gds_tight_tol_1e-12": tight.tolist(),
        "gds_default_tol_1e-8": default.tolist(),
        "gds_printed_6dp": printed.tolist(),
        "abs_delta_vs_tight": d_tight.tolist(),
        "max_abs_delta_vs_tight": float(d_tight.max()),
        "max_abs_delta_vs_default_tol": float(d_default.max()),
        "match_6dp_vs_tight": match_6dp_tight,
        "match_6dp_vs_printed_expectations": match_6dp_printed,
        "mass_sum": float(scores.sum()),
        "verdict": "PASS" if match_6dp_tight else "FAIL",
    }
    if verbose:
        print(f"fixture: {report['fixture']}  sources={report['sources']}")
        print(
            f"scipy converged in {iters} iterations (tol {TOL:g}), "
            f"mass sum {scores.sum():.12f}"
        )
        print(
            f"{'node':>4} {'scipy(contract)':>18} {'gds tol=1e-12':>18} "
            f"{'|delta|':>10} {'gds tol=1e-8':>18} {'|delta|':>10}"
        )
        for i in range(8):
            print(
                f"{i:>4} {scores[i]:>18.12f} {tight[i]:>18.12f} {d_tight[i]:>10.2e}"
                f" {default[i]:>18.12f} {d_default[i]:>10.2e}"
            )
        print(f"max |delta| vs GDS tol=1e-12 : {d_tight.max():.3e}")
        print(f"max |delta| vs GDS tol=1e-8  : {d_default.max():.3e}")
        print(f"6dp match vs GDS tol=1e-12   : {'PASS' if match_6dp_tight else 'FAIL'}")
        print(
            f"6dp match vs printed test file: "
            f"{'PASS' if match_6dp_printed else 'FAIL (nodes 1,2 -- see module docstring)'}"
        )
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="emit the report as JSON")
    p.add_argument("--out", default=None, help="write the JSON report here")
    args = p.parse_args(argv)

    report = two_cliques_self_test(verbose=not args.json)
    if args.json:
        print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
    return 0 if report["match_6dp_vs_tight"] else 1


if __name__ == "__main__":
    sys.exit(main())
