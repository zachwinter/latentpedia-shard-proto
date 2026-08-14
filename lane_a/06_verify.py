#!/usr/bin/env python
"""Lane A step 6 — independent sanity checks over the emitted artifacts.

Deliberately re-derives quantities from the shard files themselves (not from the
in-memory state of step 5) so a bug in the writer shows up here.

Checks:
  1. sum(intra_edge_count) + cut_edge_count == total simple undirected edge count
  2. sum over shards of nodes.arrow degree == 2*edges - self_loops   (self-loop = 1 entry)
  3. every node in exactly one shard; assignments.parquet covers all N nodes exactly once;
     shard node sets partition 0..N-1; global_id sorted ascending in every shard
  4. local_csr row sums == intra-degree, and intra-degree + bridge-degree == global degree
  5. bridge_out symmetric across shard pairs: count(i->j) == count(j->i), and the actual
     edge multisets match after mapping local ids back to global ids
  6. local_csr structurally symmetric within a shard, per-row sorted, indices in range
"""
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA = os.path.abspath(
    os.environ.get("LANE_A_DATA")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
)
K = 8

FAILS = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}{(' — ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def read_ipc(path):
    with pa.memory_map(path, "rb") as src:
        return pa.ipc.open_file(src).read_all()


def main():
    meta = json.load(open(os.path.join(DATA, "shard_meta.json")))
    N = meta["nodes"]
    M = meta["total_undirected_simple_edges"]
    n_self = meta["self_loops"]

    nodes, degs, csrs, bridges = [], [], [], []
    for s in range(K):
        d = os.path.join(DATA, f"shard_{s}")
        t = read_ipc(os.path.join(d, "nodes.arrow"))
        nodes.append(t.column("global_id").to_numpy().astype(np.int64))
        degs.append(t.column("degree").to_numpy().astype(np.int64))
        c = read_ipc(os.path.join(d, "local_csr.arrow"))
        csrs.append(
            (
                np.asarray(c.column("indptr")[0].values).astype(np.int64),
                np.asarray(c.column("indices")[0].values).astype(np.int64),
            )
        )
        b = read_ipc(os.path.join(d, "bridge_out.arrow"))
        bridges.append(
            (
                b.column("src_local").to_numpy().astype(np.int64),
                b.column("dst_shard").to_numpy().astype(np.int64),
                b.column("dst_local").to_numpy().astype(np.int64),
            )
        )

    # 1 -- edge accounting
    intra_sum = sum(s["intra_edge_count"] for s in meta["shards"])
    check(
        "1. sum(intra) + cut == total simple edges",
        intra_sum + meta["cut_edge_count"] == M,
        f"{intra_sum:,} + {meta['cut_edge_count']:,} == {M:,}",
    )

    # 2 -- degree sum
    dsum = int(sum(int(d.sum()) for d in degs))
    expect = 2 * M - n_self
    check(
        "2. sum(global degree) == 2*edges - self_loops",
        dsum == expect,
        f"{dsum:,} vs {expect:,} (2*{M:,} - {n_self:,})",
    )

    # 3 -- partition
    a = pq.read_table(os.path.join(DATA, "assignments.parquet"))
    nid = a.column("node_id").to_numpy()
    sid = a.column("shard_id").to_numpy()
    ok_rows = len(nid) == N
    ok_dense = np.array_equal(np.sort(nid), np.arange(N, dtype=nid.dtype))
    counts = np.bincount(sid, minlength=K)
    ok_counts = all(int(counts[s]) == len(nodes[s]) for s in range(K))
    allnodes = np.concatenate(nodes)
    allnodes.sort()
    ok_partition = len(allnodes) == N and np.array_equal(allnodes, np.arange(N, dtype=np.int64))
    ok_sorted = all(bool(np.all(np.diff(nodes[s]) > 0)) for s in range(K))
    ok_match = all(
        np.array_equal(nodes[s], np.sort(nid[sid == s]).astype(np.int64)) for s in range(K)
    )
    check("3a. assignments.parquet has one row per node, node_ids = 0..N-1", ok_rows and ok_dense, f"{len(nid):,} rows")
    check("3b. shard node sets partition 0..N-1 exactly once", ok_partition)
    check("3c. per-shard counts agree between assignments and nodes.arrow", ok_counts, str(counts.tolist()))
    check("3d. global_id strictly ascending in every nodes.arrow", ok_sorted)
    check("3e. nodes.arrow content == assignments.parquet membership", ok_match)
    del allnodes

    # 4 -- csr row sums vs degrees
    ok_rowsum, ok_degsplit, ok_nnz, ok_sortedrow, ok_range, ok_sym = True, True, True, True, True, True
    for s in range(K):
        indptr, indices = csrs[s]
        ln = len(nodes[s])
        if len(indptr) != ln + 1:
            ok_nnz = False
        rowlen = np.diff(indptr)
        intra_deg = rowlen
        bsrc = bridges[s][0]
        bdeg = np.bincount(bsrc, minlength=ln)
        if not np.array_equal(intra_deg + bdeg, degs[s]):
            ok_degsplit = False
            bad = np.flatnonzero(intra_deg + bdeg != degs[s])[:5]
            print(f"    shard {s} degree mismatch at local {bad.tolist()}")
        if int(indptr[-1]) != len(indices):
            ok_nnz = False
        if indices.size and (indices.min() < 0 or indices.max() >= ln):
            ok_range = False
        # per-row sorted (row-major key must be non-decreasing within rows)
        if indices.size > 1:
            d = np.diff(indices)
            boundary = np.zeros(len(indices) - 1, dtype=bool)
            bk = indptr[1:-1] - 1
            bk = bk[(bk >= 0) & (bk < len(boundary))]
            boundary[bk] = True
            if np.any((d <= 0) & ~boundary):
                ok_sortedrow = False
        # structural symmetry: multiset of (r,c) equals multiset of (c,r)
        rows = np.repeat(np.arange(ln, dtype=np.int64), rowlen)
        f = rows.astype(np.uint64) * np.uint64(ln) + indices.astype(np.uint64)
        r = indices.astype(np.uint64) * np.uint64(ln) + rows.astype(np.uint64)
        f.sort()
        r.sort()
        if not np.array_equal(f, r):
            ok_sym = False
        # intra edge count == (nnz + self-loops-in-shard)/2
        nself_s = int(np.count_nonzero(rows == indices))
        if (len(indices) + nself_s) // 2 != meta["shards"][s]["intra_edge_count"]:
            ok_rowsum = False
        del rows, f, r
    check("4a. len(indptr) == local_n+1 and indptr[-1] == len(indices)", ok_nnz)
    check("4b. indices within [0, local_n)", ok_range)
    check("4c. indices sorted ascending within every row", ok_sortedrow)
    check("4d. local_csr row length + bridge_out degree == GLOBAL degree", ok_degsplit)
    check("4e. csr nnz reconciles with reported intra_edge_count", ok_rowsum)
    check("4f. local_csr structurally symmetric", ok_sym)

    # 5 -- bridge symmetry
    pair_counts = np.zeros((K, K), dtype=np.int64)
    for s in range(K):
        src, ds, dl = bridges[s]
        for j in range(K):
            pair_counts[s, j] = int(np.count_nonzero(ds == j))
    ok_diag = bool(np.all(np.diag(pair_counts) == 0))
    ok_pair = bool(np.array_equal(pair_counts, pair_counts.T))
    total_bridge_rows = int(pair_counts.sum())
    check("5a. no bridge_out row targets its own shard", ok_diag)
    check("5b. bridge_out pair counts symmetric (i->j == j->i)", ok_pair, f"matrix rows {pair_counts.tolist()}")
    check(
        "5c. total bridge_out rows == 2 * cut_edge_count",
        total_bridge_rows == 2 * meta["cut_edge_count"],
        f"{total_bridge_rows:,} vs {2 * meta['cut_edge_count']:,}",
    )
    ok_edges = True
    for i in range(K):
        for j in range(i + 1, K):
            si, dsi, dli = bridges[i]
            m = dsi == j
            # i-side view of the edge as (i-endpoint global, j-endpoint global)
            ai, bi = nodes[i][si[m]], nodes[j][dli[m]]
            sj, dsj, dlj = bridges[j]
            m2 = dsj == i
            # j-side view: src is the j-endpoint, dst_local indexes into shard i
            aj, bj = nodes[i][dlj[m2]], nodes[j][sj[m2]]
            ki = np.sort(ai.astype(np.uint64) * np.uint64(1 << 27) + bi.astype(np.uint64))
            kj = np.sort(aj.astype(np.uint64) * np.uint64(1 << 27) + bj.astype(np.uint64))
            if not np.array_equal(ki, kj):
                ok_edges = False
                print(f"    bridge edge sets differ for pair ({i},{j})")
    check("5d. bridge edge sets identical (global ids) for every shard pair", ok_edges)

    print()
    if FAILS:
        print("FAILED CHECKS:", FAILS)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
