"""Build Lane B's development fixtures in the exact Lane A output format.

  fixtures/two_cliques/   8 nodes, two K4 cliques {0,1,2,3} {4,5,6,7} + bridge 3-4,
                          split 2 shards along the cliques (the GDS_PPR test graph).
  fixtures/random10k/     seeded (rng 42) planted-community graph, ~10k nodes /
                          ~100k undirected simple edges, 4 shards from a scipy
                          spectral (recursive Fiedler) partition.  Includes
                          degree-0 nodes on purpose, to exercise the mass-leak path.

Both directories are drop-in replacements for `data/` -- swapping in real Leiden
shards later is a path change only.

    .venv/bin/python fixtures/build_fixtures.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "actors"))
import shard_io  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_ppr  # noqa: E402

FIXTURE_ROOT = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# generic: adjacency + partition -> shard files
# --------------------------------------------------------------------------- #
def materialize(
    root: str,
    A: sp.csr_matrix,
    shard_of: np.ndarray,
    n_shards: int,
    sources: list[int],
    description: str,
    extra_meta: dict | None = None,
) -> dict:
    """Write shard_{i}/ dirs + shard_meta.json + ground truth for graph A."""
    t0 = time.perf_counter()
    n = A.shape[0]
    degree = np.asarray(A.sum(axis=1)).ravel().astype(np.uint64)

    # local index = position within the shard's ascending global_id list
    order = np.argsort(shard_of, kind="stable")
    members = [np.sort(np.where(shard_of == s)[0]).astype(np.int64) for s in range(n_shards)]
    local_of = np.full(n, -1, dtype=np.int64)
    for s, mem in enumerate(members):
        local_of[mem] = np.arange(len(mem), dtype=np.int64)
    del order

    # k=0 keeps self-loops in the edge enumeration (they are always intra-shard and
    # can never be cut edges); each undirected edge is listed exactly once.
    Acoo = sp.triu(A, k=0).tocoo()
    e_src, e_dst = Acoo.row.astype(np.int64), Acoo.col.astype(np.int64)
    total_edges = len(e_src)
    cut_mask = shard_of[e_src] != shard_of[e_dst]
    cut_edges = int(cut_mask.sum())

    per_shard = []
    os.makedirs(root, exist_ok=True)
    for s in range(n_shards):
        mem = members[s]
        ln = len(mem)

        # intra-shard adjacency (both directions), relabelled to local indices
        sub = A[mem][:, mem].tocsr()
        sub.sort_indices()
        indptr = sub.indptr.astype(np.uint64)
        indices = sub.indices.astype(np.uint64)

        # bridge out-edges: every cut edge appears in BOTH endpoint shards
        us = np.concatenate([e_src[cut_mask], e_dst[cut_mask]])
        vs = np.concatenate([e_dst[cut_mask], e_src[cut_mask]])
        mine = shard_of[us] == s
        b_src_local = local_of[us[mine]].astype(np.uint64)
        b_dst_shard = shard_of[vs[mine]].astype(np.int64)
        b_dst_local = local_of[vs[mine]].astype(np.uint64)
        # deterministic order: grouped by dst_shard
        o = np.lexsort((b_dst_local, b_src_local, b_dst_shard))

        shard_io.write_shard(
            os.path.join(root, f"shard_{s}"),
            global_id=mem.astype(np.uint64),
            degree=degree[mem],
            indptr=indptr,
            indices=indices,
            bridge_src_local=b_src_local[o],
            bridge_dst_shard=b_dst_shard[o],
            bridge_dst_local=b_dst_local[o],
        )
        per_shard.append(
            {
                "shard_id": s,
                "node_count": int(ln),
                # symmetric block with s self-loops and m off-diagonal edges has
                # nnz = 2m + s, so the undirected edge count is (nnz + s) / 2
                "intra_edge_count": int((sub.nnz + int(sub.diagonal().sum())) // 2),
                "bridge_out_edge_count": int(len(b_src_local)),
            }
        )
    materialize_secs = time.perf_counter() - t0

    # ---- ground truth -----------------------------------------------------
    t1 = time.perf_counter()
    truth, iters = reference_ppr.ppr(A, sources)
    truth_secs = time.perf_counter() - t1
    exact = reference_ppr.ppr_exact(A, sources)
    np.save(os.path.join(root, "ground_truth.npy"), truth)
    np.save(os.path.join(root, "ground_truth_exact.npy"), exact)

    meta = {
        "description": description,
        "csr_layout": shard_io.CSR_LAYOUT,
        "n_shards": n_shards,
        "global": {
            "node_count": int(n),
            "total_undirected_simple_edges": int(total_edges),
            "cut_edge_count": cut_edges,
            "cut_fraction": cut_edges / total_edges if total_edges else 0.0,
            "zero_degree_nodes": int((degree == 0).sum()),
            "community_count": n_shards,  # fixtures: partition == communities
            "leiden_secs": 0.0,  # fixtures use a scipy partition, not Leiden
            "materialization_secs": materialize_secs,
            "extraction_secs": materialize_secs,
            "ground_truth_secs": truth_secs,
            "ground_truth_iterations": iters,
        },
        "shards": per_shard,
        "fixture": {
            "sources": [int(s) for s in sources],
            "damping": reference_ppr.DAMPING,
            "tol": reference_ppr.TOL,
            "max_abs_iterative_vs_exact": float(np.abs(truth - exact).max()),
        },
    }
    if extra_meta:
        meta["fixture"].update(extra_meta)
    shard_io.write_meta(root, meta)
    return meta


# --------------------------------------------------------------------------- #
# fixture 1: two cliques + bridge
# --------------------------------------------------------------------------- #
def build_two_cliques() -> dict:
    root = os.path.join(FIXTURE_ROOT, "two_cliques")
    edges = []
    for clique in ([0, 1, 2, 3], [4, 5, 6, 7]):
        for i in range(len(clique)):
            for j in range(i + 1, len(clique)):
                edges.append((clique[i], clique[j]))
    edges.append((3, 4))  # the bridge
    A = reference_ppr.build_adjacency(8, np.array(edges))
    shard_of = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    return materialize(
        root, A, shard_of, 2, sources=[0],
        description="two K4 cliques {0,1,2,3} {4,5,6,7} joined by bridge 3-4; 2 shards along the cliques",
    )


# --------------------------------------------------------------------------- #
# fixture 2: seeded ~10k / ~100k with a scipy spectral 4-way partition
# --------------------------------------------------------------------------- #
def _fiedler_split(A: sp.csr_matrix, idx: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Bisect the induced subgraph on `idx` by the sign of the Fiedler vector."""
    if len(idx) < 4:
        h = len(idx) // 2
        return idx[:h], idx[h:]
    sub = A[idx][:, idx].tocsr()
    ncomp, labels = connected_components(sub, directed=False)
    if ncomp > 1:
        # keep components whole; greedily bin-pack them into two halves by size
        sizes = np.bincount(labels)
        order = np.argsort(-sizes)
        side = np.zeros(ncomp, dtype=np.int64)
        load = [0, 0]
        for c in order:
            t = 0 if load[0] <= load[1] else 1
            side[c] = t
            load[t] += sizes[c]
        mask = side[labels] == 0
        if mask.all() or (~mask).all():
            h = len(idx) // 2
            return idx[:h], idx[h:]
        return idx[mask], idx[~mask]
    deg = np.asarray(sub.sum(axis=1)).ravel()
    dinv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    dinv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    # Fiedler vector of the normalized Laplacian == 2nd-largest eigenvector of the
    # normalized adjacency N = D^-1/2 A D^-1/2.  Matvec-only (`which="LA"`), so no
    # shift-invert factorization and no LU fill-in blowup.
    N = (sp.diags(dinv_sqrt) @ sub @ sp.diags(dinv_sqrt)).tocsr()
    try:
        vals, vecs = spla.eigsh(
            N, k=2, which="LA", v0=rng.standard_normal(len(idx)), maxiter=5000
        )
        f = vecs[:, np.argsort(vals)[0]]  # 2nd largest of the two returned
    except Exception:  # pragma: no cover - degenerate fallback
        h = len(idx) // 2
        return idx[:h], idx[h:]
    thresh = np.median(f)
    mask = f <= thresh
    if mask.all() or (~mask).all():
        h = len(idx) // 2
        return idx[:h], idx[h:]
    return idx[mask], idx[~mask]


def build_random10k() -> dict:
    root = os.path.join(FIXTURE_ROOT, "random10k")
    rng = np.random.default_rng(42)

    n = 10_000
    n_isolated = 20           # degree-0 nodes: exercise the mass-leak path
    active = n - n_isolated
    n_blocks = 4
    block = rng.integers(0, n_blocks, size=active)

    # planted-community edge soup: 80% intra-block, 20% arbitrary
    target = 100_000
    n_intra, n_inter = int(target * 0.8), int(target * 0.2)
    parts_u, parts_v = [], []
    for b in range(n_blocks):
        mem = np.where(block == b)[0]
        k = n_intra // n_blocks
        parts_u.append(rng.choice(mem, size=k))
        parts_v.append(rng.choice(mem, size=k))
    parts_u.append(rng.integers(0, active, size=n_inter))
    parts_v.append(rng.integers(0, active, size=n_inter))
    u = np.concatenate(parts_u)
    v = np.concatenate(parts_v)
    keep = u != v
    edges = np.stack([u[keep], v[keep]], axis=1)

    A = reference_ppr.build_adjacency(n, edges)  # symmetrize + coalesce
    degree = np.asarray(A.sum(axis=1)).ravel()

    # scipy-computed 4-way partition: two rounds of Fiedler bisection on the giant
    # component; the isolated nodes are dealt round-robin so every shard is balanced
    # and every shard owns some degree-0 nodes.
    ncomp, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels)
    giant = np.where(labels == int(np.argmax(sizes)))[0]
    rest = np.where(labels != int(np.argmax(sizes)))[0]

    left, right = _fiedler_split(A, giant, rng)
    q0, q1 = _fiedler_split(A, left, rng)
    q2, q3 = _fiedler_split(A, right, rng)
    shard_of = np.empty(n, dtype=np.int64)
    for s, part in enumerate((q0, q1, q2, q3)):
        shard_of[part] = s
    shard_of[rest] = np.arange(len(rest)) % n_blocks

    # sources: 3 nodes with real degree, spread across shards
    cands = [int(np.where((shard_of == s) & (degree > 0))[0][0]) for s in range(3)]
    sources = sorted(cands)

    return materialize(
        root, A, shard_of, 4, sources=sources,
        description="seeded rng(42) planted-community graph ~10k nodes / ~100k undirected simple edges; 4 shards via scipy recursive Fiedler bisection; 20 degree-0 nodes",
        extra_meta={"seed": 42, "n_isolated": n_isolated},
    )


if __name__ == "__main__":
    for fn in (build_two_cliques, build_random10k):
        meta = fn()
        g = meta["global"]
        print(f"\n== {meta['description']}")
        print(
            f"   nodes={g['node_count']} edges={g['total_undirected_simple_edges']} "
            f"cut={g['cut_edge_count']} ({g['cut_fraction']:.1%}) "
            f"zero_deg={g['zero_degree_nodes']}"
        )
        print(f"   shards: {json.dumps(meta['shards'])}")
        print(
            f"   sources={meta['fixture']['sources']} gt_iters={g['ground_truth_iterations']} "
            f"iterative-vs-exact={meta['fixture']['max_abs_iterative_vs_exact']:.3e}"
        )
