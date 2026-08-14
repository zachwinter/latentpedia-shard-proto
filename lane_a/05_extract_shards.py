#!/usr/bin/env python
"""Lane A step 5 — materialise the 8 shard directories.

Per CONTRACT, for each shard i:
  data/shard_{i}/nodes.arrow      global_id uint64 (sorted asc; local index = position),
                                  degree uint64  (GLOBAL simple-undirected degree)
  data/shard_{i}/local_csr.arrow  indptr / indices, LOCAL indices, per-row sorted
  data/shard_{i}/bridge_out.arrow src_local uint64, dst_shard int64, dst_local uint64
and data/shard_meta.json globally.

Degree convention (documented in shard_meta.json): degree = number of entries in the
node's row of the simple undirected adjacency, i.e. each non-self edge {u,v} adds 1 to
deg(u) and 1 to deg(v); a self-loop adds 1 (single entry, per the contract).  This is
exactly the row length of scipy's (A + A.T) CSR, which is what GDS consumes.
"""
import json
import os
import time

import numpy as np
import pyarrow as pa

DATA = os.path.abspath(
    os.environ.get("LANE_A_DATA")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
)
K = 8
SHIFT = 27
MASK = (1 << SHIFT) - 1


def write_ipc(path, table):
    with pa.OSFile(path, "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def main():
    t0 = time.time()
    packed = np.load(os.path.join(DATA, "undirected_packed.npy"), mmap_mode="r")
    m = len(packed)
    packed = np.asarray(packed)
    u = (packed >> np.uint64(SHIFT)).astype(np.int32)
    v = (packed & np.uint64(MASK)).astype(np.int32)
    del packed
    print(f"undirected simple edges: {m:,}  ({time.time() - t0:.1f}s)", flush=True)

    node_shard = np.load(os.path.join(DATA, "node_shard.npy"))
    n = len(node_shard)

    # ---- global degree -------------------------------------------------------
    t = time.time()
    deg = np.bincount(u, minlength=n)
    deg += np.bincount(v, minlength=n)
    self_mask = u == v
    n_self = int(self_mask.sum())
    if n_self:
        deg -= np.bincount(u[self_mask], minlength=n)
    del self_mask
    print(f"global degrees computed ({time.time() - t:.1f}s), self-loops={n_self:,}", flush=True)

    # ---- local index of every node within its shard ---------------------------
    t = time.time()
    local_idx = np.zeros(n, dtype=np.int32)
    shard_nodes = []
    for s in range(K):
        ids = np.flatnonzero(node_shard == s).astype(np.int64)  # ascending by construction
        local_idx[ids] = np.arange(len(ids), dtype=np.int32)
        shard_nodes.append(ids)
    print(f"local index maps built ({time.time() - t:.1f}s)", flush=True)

    su = node_shard[u]
    sv = node_shard[v]
    intra = su == sv
    n_intra_total = int(intra.sum())
    n_cut = m - n_intra_total
    print(f"intra edges {n_intra_total:,}  cut edges {n_cut:,}  cut fraction {n_cut / m:.6f}", flush=True)
    t_extract0 = time.time()

    meta_shards = []
    for s in range(K):
        ts = time.time()
        d = os.path.join(DATA, f"shard_{s}")
        os.makedirs(d, exist_ok=True)
        ids = shard_nodes[s]
        local_n = len(ids)

        # nodes.arrow
        write_ipc(
            os.path.join(d, "nodes.arrow"),
            pa.table(
                {
                    "global_id": pa.array(ids.astype(np.uint64), type=pa.uint64()),
                    "degree": pa.array(deg[ids].astype(np.uint64), type=pa.uint64()),
                }
            ),
        )

        # ---- intra-shard CSR --------------------------------------------------
        sel = intra & (su == s)
        lu = local_idx[u[sel]].astype(np.int64)
        lv = local_idx[v[sel]].astype(np.int64)
        n_intra = len(lu)
        nonself = lu != lv
        rows = np.concatenate([lu, lv[nonself]])
        cols = np.concatenate([lv, lu[nonself]])
        del lu, lv, nonself
        nnz = len(rows)
        rowcount = np.bincount(rows, minlength=local_n)
        indptr = np.zeros(local_n + 1, dtype=np.uint64)
        np.cumsum(rowcount, out=indptr[1:])
        # Encode (row, col) in one uint64 and sort: gives row-major order with each row's
        # column list sorted ascending, without an O(nnz) argsort permutation array.
        key = rows.astype(np.uint64) * np.uint64(local_n) + cols.astype(np.uint64)
        del rows, cols
        key.sort()
        indices = (key % np.uint64(local_n)).astype(np.uint64)
        del key
        csr_tbl = pa.table(
            {
                "indptr": pa.array([indptr], type=pa.large_list(pa.uint64())),
                "indices": pa.array([indices], type=pa.large_list(pa.uint64())),
            }
        )
        write_ipc(os.path.join(d, "local_csr.arrow"), csr_tbl)
        del csr_tbl, indices, indptr

        # ---- bridge_out (both directions of every bridge edge live here) ------
        a = (~intra) & (su == s)
        b = (~intra) & (sv == s)
        src_local = np.concatenate([local_idx[u[a]], local_idx[v[b]]]).astype(np.int64)
        dst_shard = np.concatenate([sv[a], su[b]]).astype(np.int64)
        dst_local = np.concatenate([local_idx[v[a]], local_idx[u[b]]]).astype(np.int64)
        order = np.lexsort((dst_local, dst_shard, src_local))
        src_local = src_local[order]
        dst_shard = dst_shard[order]
        dst_local = dst_local[order]
        del order, a, b
        write_ipc(
            os.path.join(d, "bridge_out.arrow"),
            pa.table(
                {
                    "src_local": pa.array(src_local.astype(np.uint64), type=pa.uint64()),
                    "dst_shard": pa.array(dst_shard, type=pa.int64()),
                    "dst_local": pa.array(dst_local.astype(np.uint64), type=pa.uint64()),
                }
            ),
        )
        n_bridge = len(src_local)
        del src_local, dst_shard, dst_local, sel

        meta_shards.append(
            {
                "shard_id": s,
                "node_count": int(local_n),
                "intra_edge_count": int(n_intra),
                "csr_nnz": int(nnz),
                "bridge_out_edge_count": int(n_bridge),
                "seconds": time.time() - ts,
            }
        )
        print(f"shard {s}: n={local_n:,} intra={n_intra:,} nnz={nnz:,} bridge={n_bridge:,} ({time.time() - ts:.1f}s)", flush=True)

    t_extract = time.time() - t_extract0

    prev = {}
    for name in ("cluster_stats.json", "undirected_stats.json", "timings.json"):
        p = os.path.join(DATA, name)
        if os.path.exists(p):
            prev[name.replace(".json", "")] = json.load(open(p))

    meta = {
        "K": K,
        "nodes": int(n),
        "directed_edges": prev.get("undirected_stats", {}).get("directed_edges"),
        "total_undirected_simple_edges": int(m),
        "self_loops": n_self,
        "intra_edge_count": n_intra_total,
        "cut_edge_count": int(n_cut),
        "cut_fraction": n_cut / m,
        "leiden_community_count": prev.get("cluster_stats", {}).get("leiden_communities"),
        "largest_community": prev.get("cluster_stats", {}).get("largest_community"),
        "singleton_communities": prev.get("cluster_stats", {}).get("singleton_communities"),
        "shards": meta_shards,
        "degree_convention": (
            "GLOBAL degree in the simple undirected projection = row length of (A+A.T) CSR; "
            "each non-self edge adds 1 to each endpoint, a self-loop adds 1 to its node"
        ),
        "local_csr_layout": (
            "single Arrow IPC file, one record batch, one row; columns 'indptr' and 'indices' "
            "are large_list<uint64> — read with table.column('indptr')[0].values (zero-copy uint64 buffer). "
            "indices are LOCAL and sorted ascending within each row."
        ),
        "bridge_out_layout": (
            "every undirected bridge edge appears in BOTH endpoint shards as an out-edge; "
            "rows sorted by (src_local, dst_shard, dst_local)"
        ),
        "timings_seconds": {
            **prev.get("timings", {}),
            "undirected_projection": prev.get("undirected_stats", {}).get("seconds_total"),
            "binpack": prev.get("cluster_stats", {}).get("seconds_binpack"),
            "shard_extraction": t_extract,
        },
    }
    with open(os.path.join(DATA, "shard_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
