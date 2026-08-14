#!/usr/bin/env python
"""Lane A step 7 — fold the ladybug-shell wall times into shard_meta.json.

The shell steps run outside python, so their timings live in data/leiden.log and
data/edges.log (WALL_SECONDS emitted by run_shell.sh, plus the algo extension's own
"Leiden iteration done, took (N ms)" line).  This patches shard_meta.json in place —
it never touches the shard artifacts, so it is safe to re-run at any time.
"""
import json
import os
import re

DATA = os.path.abspath(
    os.environ.get("LANE_A_DATA")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
)


def wall(path):
    if not os.path.exists(path):
        return None
    m = re.findall(r"WALL_SECONDS ([0-9.]+)", open(path, errors="ignore").read())
    return float(m[-1]) if m else None


def leiden_algo_seconds(path):
    if not os.path.exists(path):
        return None
    m = re.findall(r"Leiden iteration done, took \((\d+) ms\)", open(path, errors="ignore").read())
    return int(m[-1]) / 1000.0 if m else None  # cumulative "so far", last line = total


def main():
    p = os.path.join(DATA, "shard_meta.json")
    meta = json.load(open(p))
    leiden_log = os.path.join(DATA, "leiden.log")
    shell_wall = wall(leiden_log)
    algo = leiden_algo_seconds(leiden_log)
    t = meta.setdefault("timings_seconds", {})
    t["leiden_shell_session_total"] = shell_wall
    t["leiden_algorithm"] = algo
    # everything in the session that is not the algorithm: extension load, PROJECT_GRAPH,
    # and the COPY ... TO parquet of 91.6M assignments
    t["projection_and_assignment_export"] = (
        round(shell_wall - algo, 3) if (shell_wall and algo) else None
    )
    t["directed_edge_export"] = wall(os.path.join(DATA, "edges.log"))
    json.dump(meta, open(p, "w"), indent=2)
    print(json.dumps(t, indent=2))


if __name__ == "__main__":
    main()
