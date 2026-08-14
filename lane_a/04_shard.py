#!/usr/bin/env python
"""Lane A step 4 — bin-pack Leiden communities into K=8 shards.

CONTRACT: "Shard = a group of Leiden communities, bin-packed by community size
(largest-first onto lightest shard)."

Reads   data/leiden.parquet   (node_id, cluster_id)  — the single Leiden run.
Writes  data/assignments.parquet (node_id, cluster_id, shard_id) for ALL nodes,
        data/node_shard.npy      (uint8, indexed by node_id — fast path for step 5),
        data/cluster_stats.json.
"""
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA = os.path.abspath(
    os.environ.get("LANE_A_DATA")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
)
K = 8


def main():
    t0 = time.time()
    tbl = pq.read_table(os.path.join(DATA, "leiden.parquet"))
    node_id = tbl.column("node_id").to_numpy().astype(np.int64, copy=False)
    cluster_id = tbl.column("cluster_id").to_numpy().astype(np.int64, copy=False)
    del tbl
    n = len(node_id)
    print(f"nodes: {n:,}", flush=True)

    # node_id is the rowid, 0..n-1, but do not assume Leiden returned them in order.
    order = np.argsort(node_id, kind="stable")
    node_id = node_id[order]
    cluster_id = cluster_id[order]
    del order
    assert node_id[0] == 0 and node_id[-1] == n - 1, "node_ids are not a dense 0..n-1 range"
    assert np.array_equal(node_id, np.arange(n, dtype=np.int64))

    clusters, sizes = np.unique(cluster_id, return_counts=True)
    n_clusters = len(clusters)
    print(f"leiden communities: {n_clusters:,}  largest: {sizes.max():,}  singletons: {int((sizes == 1).sum()):,}", flush=True)

    # Largest-first onto the lightest shard. Ties broken by cluster id for determinism.
    order = np.lexsort((clusters, -sizes))
    shard_load = np.zeros(K, dtype=np.int64)
    cluster_shard = np.empty(n_clusters, dtype=np.int64)
    for idx in order:
        s = int(np.argmin(shard_load))
        cluster_shard[idx] = s
        shard_load[s] += sizes[idx]
    print("shard node loads:", shard_load.tolist(), flush=True)

    # cluster ids are arbitrary int64 -> map via searchsorted into the sorted `clusters`.
    pos = np.searchsorted(clusters, cluster_id)
    shard_id = cluster_shard[pos].astype(np.int64)
    del pos

    np.save(os.path.join(DATA, "node_shard.npy"), shard_id.astype(np.uint8))

    out = pa.table(
        {
            "node_id": pa.array(node_id, type=pa.int64()),
            "cluster_id": pa.array(cluster_id, type=pa.int64()),
            "shard_id": pa.array(shard_id, type=pa.int64()),
        }
    )
    pq.write_table(out, os.path.join(DATA, "assignments.parquet"), compression="zstd")
    t1 = time.time()

    with open(os.path.join(DATA, "cluster_stats.json"), "w") as f:
        json.dump(
            {
                "nodes": int(n),
                "leiden_communities": int(n_clusters),
                "largest_community": int(sizes.max()),
                "singleton_communities": int((sizes == 1).sum()),
                "shard_node_counts": shard_load.tolist(),
                "seconds_binpack": t1 - t0,
            },
            f,
            indent=2,
        )
    print(f"assignments written in {t1 - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
