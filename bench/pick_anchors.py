#!/usr/bin/env python
"""Lane C: choose the A2 anchor set -- 3 nodes from ONE shard.

    python bench/pick_anchors.py --assignments data/assignments.parquet

A2 is the viewpoint-concentration demo, so the choice has to be defensible before
the answer is known.  The rule, fixed here rather than after seeing results:

  1. Restrict to a single shard (default: the one whose node count is closest to
     the median, so it is not the bin-packer's outlier).
  2. Inside it, take the largest Leiden community -- a community is the unit
     Leiden claims is internally dense, which is what "a viewpoint" means here.
  3. From that community take the 3 highest-degree nodes, using the GLOBAL degree
     in `data/shard_{i}/nodes.arrow`.  Degree breaks ties deterministically, and
     high-degree anchors are the *hard* case for concentration: if mass still
     stays in-shard when anchored on the community's hubs, the claim is real.

Prints the anchors and the ground_truth.py command to run for them, and writes
`bench/a2_anchors.json` recording the choice and its rationale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent


def load_degrees(shard_dir: Path) -> dict[int, int]:
    path = shard_dir / "nodes.arrow"
    with pa.memory_map(str(path), "rb") as src:
        try:
            table = pa.ipc.open_file(src).read_all()
        except pa.ArrowInvalid:
            src.seek(0)
            table = pa.ipc.open_stream(src).read_all()
    ids = table.column("global_id").to_numpy(zero_copy_only=False)
    deg = table.column("degree").to_numpy(zero_copy_only=False)
    return dict(zip(ids.tolist(), deg.tolist()))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assignments", type=Path, default=REPO / "data/assignments.parquet")
    p.add_argument("--data-dir", type=Path, default=REPO / "data")
    p.add_argument("--shard", type=int, default=None, help="force a shard id")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--out", type=Path, default=REPO / "bench/a2_anchors.json")
    args = p.parse_args(argv)

    if not args.assignments.exists():
        print(f"BLOCKED: {args.assignments} does not exist yet (Lane A).")
        return 2

    table = pq.read_table(args.assignments, columns=["node_id", "cluster_id", "shard_id"])
    shard = np.asarray(table.column("shard_id").to_numpy(zero_copy_only=False), dtype=np.int64)

    counts = np.bincount(shard)
    if args.shard is not None:
        target = args.shard
        why_shard = f"forced via --shard {args.shard}"
    else:
        median = np.median(counts)
        target = int(np.argmin(np.abs(counts - median)))
        why_shard = (
            f"node count {counts[target]:,} is closest to the median shard size "
            f"({median:,.0f}); shard sizes {counts.tolist()}"
        )

    mask = pc.equal(table.column("shard_id"), target)
    sub = table.filter(mask)
    nodes = np.asarray(sub.column("node_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    clusters = np.asarray(sub.column("cluster_id").to_numpy(zero_copy_only=False), dtype=np.int64)

    uniq, cnt = np.unique(clusters, return_counts=True)
    biggest = int(uniq[int(np.argmax(cnt))])
    community_size = int(cnt.max())
    members = nodes[clusters == biggest]

    degrees = load_degrees(args.data_dir / f"shard_{target}")
    member_deg = np.array([degrees.get(int(nid), 0) for nid in members], dtype=np.int64)
    order = np.lexsort((members, -member_deg))  # degree desc, id asc for ties
    chosen = members[order][: args.n].tolist()
    chosen_deg = member_deg[order][: args.n].tolist()

    record = {
        "anchor_set": "A2",
        "shard_id": target,
        "shard_selection_rationale": why_shard,
        "cluster_id": biggest,
        "cluster_size": community_size,
        "anchors": [int(c) for c in chosen],
        "anchor_degrees": [int(d) for d in chosen_deg],
        "shard_node_counts": counts.tolist(),
        "rule": (
            "median-sized shard -> largest Leiden community in it -> "
            f"top-{args.n} nodes by global degree (ties by ascending id)"
        ),
    }
    args.out.write_text(json.dumps(record, indent=2))

    print(f"shard {target}: {why_shard}")
    print(f"largest community in shard: cluster {biggest}, {community_size:,} nodes")
    print(f"A2 anchors: {chosen}  (global degrees {chosen_deg})")
    print(f"\nwrote {args.out}\n\nnext:")
    print(
        f"  .venv/bin/python bench/ground_truth.py --name A2 "
        f"--anchors {','.join(str(c) for c in chosen)} --top 50 --tolerance 0.000000001"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
