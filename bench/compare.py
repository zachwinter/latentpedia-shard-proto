#!/usr/bin/env python
"""Lane C: distributed PPR result vs monolithic ground truth.

    python bench/compare.py --distributed <file> --ground-truth bench/ground_truth_A1.json

Verdicts, straight from CONTRACT.md's validation bar:

  1. TOP-25 ORDER IDENTITY  -- the first 25 node ids, in rank order, identical.
  2. VALUE MATCH TO 6DP     -- round(score, 6) equal for every compared node.
  3. MAX ABS DELTA          -- reported for the record (the ground truth JSON
                               carries ~15 significant digits via the scaled-int
                               column, so this number is meaningful).

The distributed file may be arrow IPC, parquet, or JSON, and must expose the
columns `global_id` and `score` (JSON: either a list of objects with those keys,
or `{"results": [...]}`; `node_id` is accepted as an alias for `global_id`).

TOLERANCE WARNING
-----------------
The 6dp bar only means something when both sides reached the same fixed point.
GDS's default tolerance is 1e-8, which on the 8-node fixture leaves GDS ~9.1e-8
away from the converged answer -- enough to flip the 6th decimal (fixture nodes
1 and 2 print 0.171523 at tol=1e-8 and 0.171522 converged).  The CONTRACT has
the distributed side iterate to 1e-9, so ground truth should be captured with
`--tolerance 0.000000001` too.  This script warns loudly when the ground truth
it was handed was taken at the GDS default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ID_ALIASES = ("global_id", "node_id", "id")
SCORE_ALIASES = ("score", "rank", "value")


def _pick(colnames, aliases, what, path):
    for a in aliases:
        if a in colnames:
            return a
    raise SystemExit(
        f"{path}: no {what} column (looked for {aliases}, found {list(colnames)})"
    )


def load_distributed(path: Path) -> list[tuple[int, float]]:
    """-> [(global_id, score), ...] sorted by score desc (ties broken by id asc)."""
    suffix = path.suffix.lower()
    if suffix in (".json",):
        raw = json.loads(path.read_text())
        rows = raw["results"] if isinstance(raw, dict) else raw
        if not rows:
            return []
        id_key = _pick(rows[0].keys(), ID_ALIASES, "id", path)
        sc_key = _pick(rows[0].keys(), SCORE_ALIASES, "score", path)
        pairs = [(int(r[id_key]), float(r[sc_key])) for r in rows]
    else:
        import pyarrow as pa

        if suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
        else:  # .arrow / .feather / .ipc
            try:
                with pa.memory_map(str(path), "rb") as src:
                    table = pa.ipc.open_file(src).read_all()
            except pa.ArrowInvalid:
                with pa.memory_map(str(path), "rb") as src:
                    table = pa.ipc.open_stream(src).read_all()
        id_key = _pick(table.column_names, ID_ALIASES, "id", path)
        sc_key = _pick(table.column_names, SCORE_ALIASES, "score", path)
        ids = table.column(id_key).to_pylist()
        scores = table.column(sc_key).to_pylist()
        pairs = [(int(i), float(s)) for i, s in zip(ids, scores)]

    pairs.sort(key=lambda t: (-t[1], t[0]))
    return pairs


def load_ground_truth(path: Path) -> dict:
    gt = json.loads(path.read_text())
    gt["_pairs"] = [(int(r["node_id"]), float(r["score"])) for r in gt["results"]]
    return gt


def compare(dist: list[tuple[int, float]], gt: dict, top_k: int, dp: int) -> dict:
    gt_pairs = gt["_pairs"]
    k = min(top_k, len(gt_pairs), len(dist))

    gt_ids = [i for i, _ in gt_pairs[:k]]
    d_ids = [i for i, _ in dist[:k]]
    order_ok = gt_ids == d_ids
    first_divergence = None
    if not order_ok:
        for pos, (a, b) in enumerate(zip(gt_ids, d_ids), start=1):
            if a != b:
                first_divergence = {"position": pos, "expected": a, "got": b}
                break

    # value comparison over the ground-truth ids, wherever the distributed side has them
    d_map = dict(dist)
    rows, deltas, mismatches_6dp, missing = [], [], [], []
    for pos, (nid, gscore) in enumerate(gt_pairs[:k], start=1):
        if nid not in d_map:
            missing.append(nid)
            continue
        dscore = d_map[nid]
        delta = abs(dscore - gscore)
        ok = round(dscore, dp) == round(gscore, dp)
        deltas.append(delta)
        if not ok:
            mismatches_6dp.append(
                {"position": pos, "node_id": nid, "ground_truth": gscore, "distributed": dscore}
            )
        rows.append(
            {
                "position": pos,
                "node_id": nid,
                "ground_truth": gscore,
                "distributed": dscore,
                "abs_delta": delta,
                f"match_{dp}dp": ok,
            }
        )

    max_delta = max(deltas) if deltas else None
    values_ok = not mismatches_6dp and not missing
    return {
        "top_k": k,
        "decimal_places": dp,
        "order_identical": order_ok,
        "first_order_divergence": first_divergence,
        "values_match": values_ok,
        "missing_from_distributed": missing,
        "mismatches": mismatches_6dp,
        "max_abs_delta": max_delta,
        "rows": rows,
        "pass": bool(order_ok and values_ok),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--distributed", required=True, type=Path)
    p.add_argument("--ground-truth", required=True, type=Path)
    p.add_argument("--top-k", type=int, default=25, help="CONTRACT bar: 25")
    p.add_argument("--dp", type=int, default=6, help="CONTRACT bar: 6 decimal places")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--quiet", action="store_true", help="verdict lines only")
    args = p.parse_args(argv)

    dist = load_distributed(args.distributed)
    gt = load_ground_truth(args.ground_truth)
    verdict = compare(dist, gt, args.top_k, args.dp)
    verdict["distributed_file"] = str(args.distributed)
    verdict["ground_truth_file"] = str(args.ground_truth)
    verdict["anchor_set"] = gt.get("anchor_set")
    verdict["anchors"] = gt.get("anchors")
    verdict["ground_truth_tolerance"] = gt.get("tolerance")

    tol = gt.get("tolerance")
    tol_warning = isinstance(tol, str) and "default" in tol
    verdict["tolerance_warning"] = tol_warning

    if not args.quiet:
        print(f"anchor set : {verdict['anchor_set']} anchors={verdict['anchors']}")
        print(f"ground truth: {args.ground_truth}  (tolerance {tol})")
        print(f"distributed : {args.distributed}  ({len(dist)} rows)")
        if tol_warning:
            print(
                "  ** WARNING: ground truth was taken at the GDS DEFAULT tolerance (1e-8).\n"
                "     That is ~1e-7 from the fixed point and can flip the 6th decimal.\n"
                "     Re-capture with: ground_truth.py --tolerance 0.000000001"
            )
        print()
        print(
            f"{'pos':>4} {'node_id':>12} {'ground truth':>18} {'distributed':>18} "
            f"{'|delta|':>11}  {args.dp}dp"
        )
        for r in verdict["rows"]:
            flag = "ok" if r[f"match_{args.dp}dp"] else "MISMATCH"
            print(
                f"{r['position']:>4} {r['node_id']:>12} {r['ground_truth']:>18.12f} "
                f"{r['distributed']:>18.12f} {r['abs_delta']:>11.3e}  {flag}"
            )
        print()

    print(f"top-{verdict['top_k']} order identity : "
          f"{'PASS' if verdict['order_identical'] else 'FAIL'}")
    if verdict["first_order_divergence"]:
        d = verdict["first_order_divergence"]
        print(f"   first divergence at position {d['position']}: "
              f"expected {d['expected']}, got {d['got']}")
    print(f"{args.dp}dp value match       : "
          f"{'PASS' if verdict['values_match'] else 'FAIL'}")
    if verdict["missing_from_distributed"]:
        print(f"   missing node ids: {verdict['missing_from_distributed']}")
    for m in verdict["mismatches"][:10]:
        print(f"   pos {m['position']} node {m['node_id']}: "
              f"{m['ground_truth']:.12f} vs {m['distributed']:.12f}")
    if verdict["max_abs_delta"] is not None:
        print(f"max abs delta           : {verdict['max_abs_delta']:.3e}")
    print(f"VERDICT                 : {'PASS' if verdict['pass'] else 'FAIL'}")

    if args.json_out:
        args.json_out.write_text(json.dumps(verdict, indent=2))

    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
