#!/usr/bin/env python
"""Lane C: aggregate Lane A (shard_meta.json) + Lane B (coordinator stats) +
Lane C (ground truth, comparison verdict) into the writeup's numbers table.

    python bench/metrics.py \
        --shard-meta data/shard_meta.json \
        --coordinator data/coordinator_stats.json \
        --ground-truth bench/ground_truth_A1_tol1e-9.json \
        --comparison bench/comparison_A1.json \
        --assignments data/assignments.parquet \
        --distributed data/ppr_A1_distributed.parquet \
        --out bench/metrics.json --markdown bench/metrics.md

Every input is optional.  Anything absent comes out as `PENDING <lane>` in the
table rather than crashing, so the writeup can be filled in incrementally as the
lanes land.  Key lookup is alias-tolerant and recursive: Lane A and Lane B only
committed to the *contents* of their JSON in CONTRACT.md, not to exact spellings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PENDING = "PENDING"

# Wikidata scale constants from CONTRACT.md (§Environment).
N_NODES = 91_600_000
N_DIRECTED_EDGES = 766_500_000
# Monolithic GDS_PPR wall time is read from the ground-truth JSON, not hard-coded.


def find_key(obj, aliases, default=None, allow_list=False):
    """Recursive alias-tolerant lookup; first match wins, breadth-first.

    `allow_list=True` also returns list values (Lane B reports
    `boundary_bytes_per_round` / `round_secs` as per-round lists).
    """
    aliases = [a.lower() for a in aliases]
    queue = [obj]
    while queue:
        cur = queue.pop(0)
        if isinstance(cur, dict):
            lowered = {k.lower(): v for k, v in cur.items()}
            for a in aliases:
                if a in lowered:
                    val = lowered[a]
                    if isinstance(val, dict):
                        continue
                    if isinstance(val, list) and not allow_list:
                        continue
                    return val
            queue.extend(v for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            queue.extend(v for v in cur if isinstance(v, (dict, list)))
    return default


def load_json(path: Path | None):
    if path and path.exists():
        return json.loads(path.read_text())
    return None


def fmt(value, spec="", suffix="", lane=""):
    if value is None:
        return f"{PENDING} {lane}".strip()
    try:
        return format(value, spec) + suffix
    except (TypeError, ValueError):
        return str(value)


def human_bytes(n):
    if n is None:
        return None
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def viewpoint_concentration(distributed_path: Path, assignments_path: Path, top_n=None):
    """Per-shard fraction of total PPR mass -- the 'viewpoint concentration' claim."""
    import pyarrow.parquet as pq
    import pyarrow as pa
    import numpy as np

    suffix = distributed_path.suffix.lower()
    if suffix == ".parquet":
        table = pq.read_table(distributed_path)
    elif suffix == ".json":
        raw = json.loads(distributed_path.read_text())
        rows = raw["results"] if isinstance(raw, dict) else raw
        idk = "global_id" if "global_id" in rows[0] else "node_id"
        sck = "score" if "score" in rows[0] else "rank"
        table = pa.table(
            {
                "global_id": pa.array([int(r[idk]) for r in rows], pa.int64()),
                "score": pa.array([float(r[sck]) for r in rows], pa.float64()),
            }
        )
    else:
        with pa.memory_map(str(distributed_path), "rb") as src:
            table = pa.ipc.open_file(src).read_all()

    idk = "global_id" if "global_id" in table.column_names else "node_id"
    sck = "score" if "score" in table.column_names else "rank"
    ids = np.asarray(table.column(idk).to_numpy(zero_copy_only=False), dtype=np.int64)
    scores = np.asarray(table.column(sck).to_numpy(zero_copy_only=False), dtype=np.float64)

    assign = pq.read_table(assignments_path, columns=["node_id", "shard_id"])
    a_ids = np.asarray(assign.column("node_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    a_shard = np.asarray(assign.column("shard_id").to_numpy(zero_copy_only=False), dtype=np.int64)

    order = np.argsort(a_ids)
    pos = np.searchsorted(a_ids[order], ids)
    pos = np.clip(pos, 0, len(a_ids) - 1)
    shard_of = a_shard[order][pos]
    found = a_ids[order][pos] == ids
    if not found.all():
        scores = scores[found]
        shard_of = shard_of[found]

    total = float(scores.sum())
    per_shard = {}
    for s in range(int(shard_of.max()) + 1 if shard_of.size else 0):
        m = float(scores[shard_of == s].sum())
        per_shard[str(s)] = {
            "mass": m,
            "fraction": (m / total) if total else 0.0,
            "nodes_with_mass": int((shard_of == s).sum()),
        }
    top = max(per_shard.items(), key=lambda kv: kv[1]["fraction"], default=(None, {}))
    return {
        "total_mass_accounted": total,
        "per_shard": per_shard,
        "top_shard": top[0],
        "top_shard_fraction": top[1].get("fraction"),
    }


def collect(args) -> dict:
    shard_meta = load_json(args.shard_meta)
    coord = load_json(args.coordinator)
    gt = load_json(args.ground_truth)
    cmp_ = load_json(args.comparison)

    m: dict = {"sources": {}}
    m["sources"]["shard_meta"] = str(args.shard_meta) if shard_meta else None
    m["sources"]["coordinator"] = str(args.coordinator) if coord else None
    m["sources"]["ground_truth"] = str(args.ground_truth) if gt else None
    m["sources"]["comparison"] = str(args.comparison) if cmp_ else None

    # ---- claim (i): leiden cut fraction -------------------------------------
    cut_fraction = find_key(shard_meta, ["cut_fraction", "cutfraction", "cut_edge_fraction"])
    cut_edges = find_key(shard_meta, ["cut_edge_count", "cut_edges", "n_cut_edges"])
    total_edges = find_key(
        shard_meta,
        ["total_undirected_simple_edges", "total_edges", "undirected_simple_edges", "n_edges"],
    )
    communities = find_key(
        shard_meta, ["leiden_community_count", "community_count", "n_communities", "communities"]
    )
    if cut_fraction is None and cut_edges and total_edges:
        cut_fraction = cut_edges / total_edges
    m["sharding"] = {
        "k_shards": find_key(shard_meta, ["k", "k_shards", "n_shards"], 8),
        "leiden_communities": communities,
        "total_undirected_simple_edges": total_edges,
        "cut_edges": cut_edges,
        "cut_fraction": cut_fraction,
        "leiden_wall_s": find_key(shard_meta, ["leiden_wall_s", "leiden_seconds", "leiden_time_s"]),
        "materialization_wall_s": find_key(
            shard_meta, ["materialization_wall_s", "materialization_time_s"]
        ),
        "extraction_wall_s": find_key(shard_meta, ["extraction_wall_s", "extraction_time_s"]),
        "directed_edges_in_db": N_DIRECTED_EDGES,
        "nodes": find_key(shard_meta, ["total_nodes", "n_nodes", "node_count"], N_NODES),
    }

    # ---- claim (ii): boundary bytes per round vs total edge volume ----------
    # Lane B emits `boundary_bytes_per_round` as a LIST (one entry per round).
    per_round = find_key(
        coord,
        ["boundary_bytes_per_round", "bytes_per_round", "boundary_bytes"],
        allow_list=True,
    )
    total_boundary_bytes = find_key(
        coord, ["boundary_bytes_total", "total_boundary_bytes", "bytes_total"]
    )
    rounds_list = per_round if isinstance(per_round, list) else None
    if rounds_list:
        numeric = [v for v in rounds_list if isinstance(v, (int, float))]
        if numeric:
            if total_boundary_bytes is None:
                total_boundary_bytes = sum(numeric)
            bytes_per_round = sum(numeric) / len(numeric)
            peak_round_bytes = max(numeric)
        else:  # list of per-round dicts
            vals = [
                r.get("boundary_bytes", r.get("bytes"))
                for r in rounds_list
                if isinstance(r, dict) and (r.get("boundary_bytes") or r.get("bytes"))
            ]
            bytes_per_round = sum(vals) / len(vals) if vals else None
            peak_round_bytes = max(vals) if vals else None
            if vals and total_boundary_bytes is None:
                total_boundary_bytes = sum(vals)
    else:
        bytes_per_round = per_round if isinstance(per_round, (int, float)) else None
        peak_round_bytes = None

    # baseline: shipping the whole simple undirected graph as a CSR of uint64s
    # (2 endpoints per undirected edge in adjacency form -> 2 * E * 8 bytes)
    full_graph_bytes = (2 * total_edges * 8) if total_edges else None
    m["exchange"] = {
        "boundary_bytes_per_round": bytes_per_round,
        "peak_round_bytes": peak_round_bytes,
        "total_boundary_bytes": total_boundary_bytes,
        "full_graph_csr_bytes": full_graph_bytes,
        "bytes_per_round_over_full_graph": (
            bytes_per_round / full_graph_bytes if bytes_per_round and full_graph_bytes else None
        ),
        "total_over_full_graph": (
            total_boundary_bytes / full_graph_bytes
            if total_boundary_bytes and full_graph_bytes
            else None
        ),
        "per_round_detail": rounds_list,
    }

    # ---- claim (iii): iterations + wall time --------------------------------
    iterations = find_key(coord, ["iterations", "rounds_completed", "n_iterations", "n_rounds"])
    dist_wall = find_key(
        coord,
        [
            "wall_secs",  # <- Lane B's actual key
            "wall_time_s",
            "wall_s",
            "distributed_wall_s",
            "elapsed_s",
            "total_wall_s",
        ],
    )
    if dist_wall is None:
        ms = find_key(coord, ["wall_time_ms", "elapsed_ms", "total_wall_ms"])
        dist_wall = ms / 1000.0 if ms else None
    mono_ms = gt.get("ppr_execute_ms") if gt else None
    proj_ms = gt.get("projection_ms") if gt else None
    m["timing"] = {
        "iterations": iterations,
        "distributed_wall_s": dist_wall,
        "monolithic_ppr_s": mono_ms / 1000.0 if mono_ms else None,
        "monolithic_projection_s": proj_ms / 1000.0 if proj_ms else None,
        "monolithic_total_s": (
            (mono_ms + proj_ms) / 1000.0 if mono_ms and proj_ms else None
        ),
        "speedup_vs_monolithic_ppr": (
            (mono_ms / 1000.0) / dist_wall if mono_ms and dist_wall else None
        ),
    }

    # ---- claim (iv): accuracy ----------------------------------------------
    m["accuracy"] = {
        "anchor_set": (cmp_ or gt or {}).get("anchor_set"),
        "anchors": (cmp_ or gt or {}).get("anchors"),
        "ground_truth_tolerance": gt.get("tolerance") if gt else None,
        "top_k": cmp_.get("top_k") if cmp_ else None,
        "order_identical": cmp_.get("order_identical") if cmp_ else None,
        "values_match_6dp": cmp_.get("values_match") if cmp_ else None,
        "max_abs_delta": cmp_.get("max_abs_delta") if cmp_ else None,
        "verdict": cmp_.get("pass") if cmp_ else None,
    }

    # ---- claim (v): viewpoint concentration ---------------------------------
    if args.distributed and args.assignments and args.distributed.exists() and args.assignments.exists():
        try:
            m["viewpoint_concentration"] = viewpoint_concentration(
                args.distributed, args.assignments
            )
        except Exception as exc:  # noqa: BLE001 - report, don't abort the table
            m["viewpoint_concentration"] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        m["viewpoint_concentration"] = None

    return m


def to_markdown(m: dict) -> str:
    s, e, t, a = m["sharding"], m["exchange"], m["timing"], m["accuracy"]
    v = m.get("viewpoint_concentration") or {}

    def cell(val, spec="", suffix="", lane=""):
        return fmt(val, spec, suffix, lane)

    lines = [
        "# latentpedia-shard-proto — numbers",
        "",
        "| claim (Discussion #2) | measurement | value |",
        "| --- | --- | --- |",
        f"| (i) leiden minimizes cut edges by construction | cut fraction of undirected simple edges "
        f"| {cell(s['cut_fraction'], '.4%', lane='Lane A')} |",
        f"| | cut edges / total edges | "
        f"{cell(s['cut_edges'], ',', lane='Lane A')} / {cell(s['total_undirected_simple_edges'], ',', lane='Lane A')} |",
        f"| | leiden communities | {cell(s['leiden_communities'], ',', lane='Lane A')} |",
        f"| (ii) only boundary mass crosses the wire | boundary bytes per round | "
        f"{human_bytes(e['boundary_bytes_per_round']) or PENDING + ' Lane B'} |",
        f"| | total boundary bytes, all rounds | "
        f"{human_bytes(e['total_boundary_bytes']) or PENDING + ' Lane B'} |",
        f"| | vs shipping the whole CSR ({human_bytes(e['full_graph_csr_bytes']) or PENDING + ' Lane A'}) | "
        f"{cell(e['total_over_full_graph'], '.6%', lane='Lanes A+B')} |",
        f"| (iii) distributed PPR is competitive | iterations to converge | "
        f"{cell(t['iterations'], ',', lane='Lane B')} |",
        f"| | distributed wall time | {cell(t['distributed_wall_s'], '.1f', ' s', 'Lane B')} |",
        f"| | monolithic GDS_PPR wall time | {cell(t['monolithic_ppr_s'], '.1f', ' s', 'Lane C')} |",
        f"| | speedup | {cell(t['speedup_vs_monolithic_ppr'], '.2f', '×', 'Lanes B+C')} |",
        f"| (iv) digit-for-digit accuracy | top-{cell(a['top_k'], lane='')} order identity | "
        f"{'PASS' if a['order_identical'] else (PENDING + ' Lanes B+C' if a['order_identical'] is None else 'FAIL')} |",
        f"| | 6dp value match | "
        f"{'PASS' if a['values_match_6dp'] else (PENDING + ' Lanes B+C' if a['values_match_6dp'] is None else 'FAIL')} |",
        f"| | max abs delta | {cell(a['max_abs_delta'], '.3e', lane='Lanes B+C')} |",
        f"| (v) viewpoint concentration | top shard's share of PPR mass | "
        f"{cell(v.get('top_shard_fraction'), '.2%', lane='Lanes A+B')} |",
        "",
        f"Anchor set: {a['anchor_set'] or PENDING}  anchors={a['anchors'] or PENDING}  ",
        f"Ground-truth tolerance: {a['ground_truth_tolerance'] or PENDING}",
        "",
    ]

    if v.get("per_shard"):
        lines += ["## per-shard PPR mass", "", "| shard | mass | fraction | nodes with mass |", "| --- | --- | --- | --- |"]
        for sid, d in sorted(v["per_shard"].items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| {sid} | {d['mass']:.9f} | {d['fraction']:.4%} | {d['nodes_with_mass']:,} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parent.parent
    p.add_argument("--shard-meta", type=Path, default=repo / "data/shard_meta.json")
    p.add_argument("--coordinator", type=Path, default=repo / "data/coordinator_stats.json")
    # default: the tolerance-MATCHED capture; the default-tolerance one is not a
    # valid baseline for a 6dp bar (see writeup.md, "A note on tolerance").
    p.add_argument(
        "--ground-truth", type=Path, default=repo / "bench/ground_truth_A1_tol1e-9.json"
    )
    p.add_argument("--comparison", type=Path, default=None)
    p.add_argument("--assignments", type=Path, default=repo / "data/assignments.parquet")
    p.add_argument("--distributed", type=Path, default=None)
    p.add_argument("--out", type=Path, default=repo / "bench/metrics.json")
    p.add_argument("--markdown", type=Path, default=repo / "bench/metrics.md")
    args = p.parse_args(argv)

    m = collect(args)
    args.out.write_text(json.dumps(m, indent=2, default=str))
    md = to_markdown(m)
    args.markdown.write_text(md)
    print(md)
    print(f"\nwrote {args.out} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
