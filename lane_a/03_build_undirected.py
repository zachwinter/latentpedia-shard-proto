#!/usr/bin/env python
"""Lane A step 3 — build the SIMPLE UNDIRECTED projection from the directed edge dump.

CONTRACT: "symmetrize (A + A.T), coalesce parallel edges and reciprocal pairs,
self-loops become a single entry."

Tactic: node rowids are < 2^27 (91.6M < 134.2M), so an undirected edge {u,v} packs
losslessly into one uint64 as  min(u,v) << 27 | max(u,v).  Packing IS the symmetrisation:
u->v and v->u collapse to the same key, as do parallel edges, and a self-loop u->u
packs to a single key.  One np.unique over the packed array therefore performs the whole
projection in one pass.

766.5M directed edges -> 6.1 GB of packed uint64, sorted in place.  Peak RSS ~13 GB.

Output: data/undirected_packed.npy  (uint64, sorted ascending, unique)
"""
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

DATA = os.environ.get("LANE_A_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
DATA = os.path.abspath(DATA)
SRC = os.path.join(DATA, "edges_directed.parquet")
OUT = os.path.join(DATA, "undirected_packed.npy")

SHIFT = 27
MASK = (1 << SHIFT) - 1


def main():
    t0 = time.time()
    pf = pq.ParquetFile(SRC)
    n_rows = pf.metadata.num_rows
    print(f"directed edges in parquet: {n_rows:,}", flush=True)

    packed = np.empty(n_rows, dtype=np.uint64)
    pos = 0
    for batch in pf.iter_batches(batch_size=16_000_000, columns=["src", "dst"]):
        u = batch.column(0).to_numpy(zero_copy_only=False).astype(np.uint64, copy=False)
        v = batch.column(1).to_numpy(zero_copy_only=False).astype(np.uint64, copy=False)
        if u.max(initial=0) > MASK or v.max(initial=0) > MASK:
            sys.exit("rowid exceeds 2^27 — the packing assumption is broken")
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        np.left_shift(lo, np.uint64(SHIFT), out=lo)
        np.bitwise_or(lo, hi, out=lo)
        packed[pos : pos + len(lo)] = lo
        pos += len(lo)
        del u, v, lo, hi
        print(f"  packed {pos:,}/{n_rows:,}", flush=True)
    assert pos == n_rows, (pos, n_rows)
    t_pack = time.time()
    print(f"pack: {t_pack - t0:.1f}s", flush=True)

    # In-place sort then run-length dedupe: avoids np.unique's extra full copy.
    packed.sort(kind="stable")
    t_sort = time.time()
    print(f"sort: {t_sort - t_pack:.1f}s", flush=True)

    keep = np.empty(n_rows, dtype=bool)
    keep[0] = True
    np.not_equal(packed[1:], packed[:-1], out=keep[1:])
    uniq = packed[keep]
    del keep, packed
    t_uniq = time.time()
    print(f"dedupe: {t_uniq - t_sort:.1f}s  unique undirected simple edges: {len(uniq):,}", flush=True)

    n_self = int(np.count_nonzero((uniq >> np.uint64(SHIFT)) == (uniq & np.uint64(MASK))))
    print(f"self-loops: {n_self:,}", flush=True)

    np.save(OUT, uniq)
    t_end = time.time()
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e9:.2f} GB) in {t_end - t_uniq:.1f}s", flush=True)

    with open(os.path.join(DATA, "undirected_stats.json"), "w") as f:
        json.dump(
            {
                "directed_edges": int(n_rows),
                "undirected_simple_edges": int(len(uniq)),
                "self_loops": n_self,
                "seconds_pack": t_pack - t0,
                "seconds_sort": t_sort - t_pack,
                "seconds_dedupe": t_uniq - t_sort,
                "seconds_total": t_end - t0,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
