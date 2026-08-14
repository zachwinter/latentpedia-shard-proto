#!/usr/bin/env python
"""Lane A self-test — runs steps 03/04/05/06 over a small synthetic graph in a temp dir
and cross-checks the shard artifacts against a scipy-built (A+A.T) reference.

    .venv/bin/python lane_a/test_pipeline.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def main():
    tmp = tempfile.mkdtemp(prefix="lane_a_test_")
    rng = np.random.default_rng(7)
    N = 5000
    M = 60000
    src = rng.integers(0, N, M)
    dst = rng.integers(0, N, M)
    # force some self-loops, some duplicates, some reciprocal pairs
    src[:200] = dst[:200]
    src[200:400] = src[400:600]
    dst[200:400] = dst[400:600]
    src[600:800], dst[600:800] = dst[800:1000], src[800:1000]
    pq.write_table(
        pa.table({"src": pa.array(src, pa.int64()), "dst": pa.array(dst, pa.int64())}),
        os.path.join(tmp, "edges_directed.parquet"),
    )
    # synthetic "leiden" communities: 137 clusters of wildly uneven size
    clusters = rng.integers(0, 137, N) * 1000 + 7  # non-contiguous cluster ids on purpose
    order = rng.permutation(N)  # and rows out of node_id order on purpose
    pq.write_table(
        pa.table(
            {
                "node_id": pa.array(order.astype(np.int64), pa.int64()),
                "cluster_id": pa.array(clusters[order].astype(np.int64), pa.int64()),
            }
        ),
        os.path.join(tmp, "leiden.parquet"),
    )

    env = dict(os.environ, LANE_A_DATA=tmp)
    for step in ("03_build_undirected.py", "04_shard.py", "05_extract_shards.py", "06_verify.py"):
        print(f"\n===== {step} =====", flush=True)
        r = subprocess.run([PY, os.path.join(HERE, step)], env=env)
        if r.returncode != 0:
            sys.exit(f"{step} failed")

    # ---- independent scipy cross-check ----------------------------------------
    A = sp.coo_matrix((np.ones(M, np.int8), (src, dst)), shape=(N, N)).tocsr()
    S = (A + A.T).tocsr()
    S.data[:] = 1
    ref_deg = np.diff(S.indptr)
    meta = json.load(open(os.path.join(tmp, "shard_meta.json")))
    nself = int((S.diagonal() > 0).sum())
    ref_edges = (S.nnz + nself) // 2
    assert meta["total_undirected_simple_edges"] == ref_edges, (
        meta["total_undirected_simple_edges"],
        ref_edges,
    )
    assert meta["self_loops"] == nself, (meta["self_loops"], nself)

    for s in range(8):
        d = os.path.join(tmp, f"shard_{s}")
        with pa.memory_map(os.path.join(d, "nodes.arrow")) as f:
            t = pa.ipc.open_file(f).read_all()
        gid = t.column("global_id").to_numpy().astype(np.int64)
        deg = t.column("degree").to_numpy().astype(np.int64)
        assert np.array_equal(deg, ref_deg[gid]), f"shard {s} degree != scipy (A+A.T) row length"
        # local CSR must equal the scipy submatrix restricted to this shard
        with pa.memory_map(os.path.join(d, "local_csr.arrow")) as f:
            c = pa.ipc.open_file(f).read_all()
        indptr = np.asarray(c.column("indptr")[0].values).astype(np.int64)
        indices = np.asarray(c.column("indices")[0].values).astype(np.int64)
        sub = S[gid][:, gid]
        assert np.array_equal(indptr, sub.indptr), f"shard {s} indptr != scipy submatrix"
        assert np.array_equal(indices, sub.indices), f"shard {s} indices != scipy submatrix"

    print("\nscipy cross-check: PASS (degrees and local CSRs match (A+A.T) exactly)")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
