#!/usr/bin/env python
"""Lane C: monolithic GDS_PPR ground truth from the ladybug shell (READ-ONLY).

Drives `lbug -r` on the wikidata DB, runs

    LOAD EXTENSION <algo>;
    CALL TIMEOUT=<ms>;
    CALL PROJECT_GRAPH('G', ['wikidata_node'], ['wikidata_rel']);
    CALL GDS_PPR('G', [<anchors>]) RETURN node.rowid, rank, <scaled rank>
      ORDER BY rank DESC LIMIT <top>;

and captures the FULL top-N plus per-statement wall times.

Two shell details this works around:
  * the default `box` output mode truncates tables to 20 displayed rows.  `-m csv`
    prints every row, so a single PPR execution yields the whole top-50 -- no
    SKIP/LIMIT windowing, which matters because each window would re-run the
    ~130 s PPR.
  * doubles are formatted to 6 decimal places in every output mode (that is
    exactly the CONTRACT's 6dp bar, but leaves no headroom for a max-abs-delta
    measurement).  So the query also returns `cast(rank * 1e15 AS INT64)`,
    giving ~15 significant digits of the same value.  `score` in the JSON is
    reconstructed from that column; `score_6dp` is what the shell displayed.

Never opens the DB for write: `-r` is always passed and is not configurable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SHELL = Path.home() / "Dev/ladybug/build/relwithdebinfo/tools/shell/lbug"
DEFAULT_DB = Path.home() / "Dev/wikidata-scale-test/wikidata.lbdb"
DEFAULT_EXT = Path.home() / "Dev/ladybug/extension/algo/build/libalgo.lbug_extension"

# rank * SCALE is returned as an INT64 to recover precision past the shell's 6dp.
SCALE = 10**15

TIME_RE = re.compile(
    r"^Time:\s*([\d.]+)ms\s*\(compiling\),\s*([\d.]+)ms\s*\(executing\)"
)
TUPLES_RE = re.compile(r"^\((\d+) tuples?(?:, \d+ shown)?\)$")
COLUMNS_RE = re.compile(r"^\((\d+) columns?\)$")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def plain_float(value: float) -> str:
    """Decimal literal with no exponent (the Cypher parser gets no `1e-09`)."""
    return f"{value:.20f}".rstrip("0").rstrip(".") or "0"


def build_script(
    anchors: list[int],
    ext_path: Path,
    timeout_ms: int,
    top: int,
    damping: float | None,
    tolerance: float | None,
) -> str:
    anchor_list = ", ".join(str(a) for a in anchors)
    opts = ""
    if damping is not None:
        opts += f", dampingFactor := {plain_float(damping)}"
    if tolerance is not None:
        # written out longhand -- never hand the parser 1e-09
        opts += f", tolerance := {plain_float(tolerance)}"
    return "\n".join(
        [
            f"LOAD EXTENSION '{ext_path}';",
            f"CALL TIMEOUT={timeout_ms};",
            "CALL PROJECT_GRAPH('G', ['wikidata_node'], ['wikidata_rel']);",
            f"CALL GDS_PPR('G', [{anchor_list}]{opts}) "
            f"RETURN node.rowid AS node_id, rank AS score_6dp, "
            f"cast(rank * {SCALE} AS INT64) AS scaled "
            f"ORDER BY rank DESC LIMIT {top};",
            "",
        ]
    )


def parse_statements(raw: str) -> list[dict]:
    """Split shell output into per-statement blocks.

    A statement ends with the `(N tuples)` / `(N columns)` / `Time: ...` trailer.
    Everything before that trailer since the previous statement is CSV payload
    (header row first).
    """
    statements: list[dict] = []
    pending: list[str] = []
    tuples = columns = None
    for line in strip_ansi(raw).splitlines():
        line = line.rstrip("\r")
        m = TUPLES_RE.match(line)
        if m:
            tuples = int(m.group(1))
            continue
        m = COLUMNS_RE.match(line)
        if m:
            columns = int(m.group(1))
            continue
        m = TIME_RE.match(line)
        if m:
            statements.append(
                {
                    "rows": [r for r in pending if r.strip()],
                    "tuples": tuples,
                    "columns": columns,
                    "compile_ms": float(m.group(1)),
                    "execute_ms": float(m.group(2)),
                }
            )
            pending, tuples, columns = [], None, None
            continue
        if line.startswith(("Opening the database", "Enter \":help\"")):
            continue
        pending.append(line)
    return statements


def parse_csv_rows(rows: list[str]) -> list[dict]:
    if not rows:
        return []
    header = rows[0].split(",")
    out = []
    for row in rows[1:]:
        parts = row.split(",")
        if len(parts) != len(header):
            continue
        out.append(dict(zip(header, parts)))
    return out


def run(args: argparse.Namespace) -> dict:
    script = build_script(
        args.anchors,
        args.extension,
        args.timeout_ms,
        args.top,
        args.damping,
        args.tolerance,
    )
    cmd = [
        str(args.shell),
        "-r",  # READ-ONLY, always.
        "-m",
        "csv",
        "-b",  # no progress bar -> parseable output
        str(args.db),
    ]
    started = time.time()
    proc = subprocess.run(
        cmd, input=script, capture_output=True, text=True, cwd=str(args.db.parent)
    )
    wall = time.time() - started
    raw = proc.stdout + proc.stderr
    statements = parse_statements(raw)

    # statements: 0 = LOAD EXTENSION, 1 = TIMEOUT, 2 = PROJECT_GRAPH, 3 = GDS_PPR
    by_index = {i: s for i, s in enumerate(statements)}
    projection = by_index.get(2, {})
    ppr = by_index.get(3, {})

    results = []
    for pos, row in enumerate(parse_csv_rows(ppr.get("rows", [])), start=1):
        scaled = int(row["scaled"])
        results.append(
            {
                "position": pos,
                "node_id": int(row["node_id"]),
                "score": scaled / SCALE,
                "score_6dp": float(row["score_6dp"]),
                "scaled_int": scaled,
            }
        )

    return {
        "anchor_set": args.name,
        "anchors": args.anchors,
        "db": str(args.db),
        "shell": str(args.shell),
        "read_only": True,
        "damping": args.damping if args.damping is not None else "gds_default(0.85)",
        "tolerance": (
            args.tolerance if args.tolerance is not None else "gds_default(1e-8)"
        ),
        "top_n_requested": args.top,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "projection_ms": projection.get("execute_ms"),
        "ppr_compile_ms": ppr.get("compile_ms"),
        "ppr_execute_ms": ppr.get("execute_ms"),
        "session_wall_s": wall,
        "returncode": proc.returncode,
        "results": results,
        "script": script,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="A1", help="anchor set label, e.g. A1")
    p.add_argument(
        "--anchors",
        default="0",
        help="comma-separated global rowids (default: 0, the top-PageRank entity)",
    )
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--damping", type=float, default=None)
    p.add_argument("--tolerance", type=float, default=None)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--shell", type=Path, default=DEFAULT_SHELL)
    p.add_argument("--extension", type=Path, default=DEFAULT_EXT)
    p.add_argument("--timeout-ms", type=int, default=86400000)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--raw-log", type=Path, default=None, help="also dump the raw shell transcript"
    )
    args = p.parse_args(argv)
    args.anchors = [int(a) for a in args.anchors.split(",") if a.strip() != ""]

    for path in (args.shell, args.db, args.extension):
        if not os.path.exists(path):
            print(f"missing: {path}", file=sys.stderr)
            return 2

    out = args.out or (REPO / "bench" / f"ground_truth_{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    result = run(args)
    if not result["results"]:
        print("NO RESULTS PARSED -- see script/returncode below", file=sys.stderr)
        print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))
        return 1

    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out} ({len(result['results'])} rows)")
    print(
        f"projection {result['projection_ms']:.0f}ms  "
        f"ppr {result['ppr_execute_ms']:.0f}ms  session {result['session_wall_s']:.1f}s"
    )
    for r in result["results"][:10]:
        print(f"  {r['position']:>3}  {r['node_id']:>10}  {r['score']:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
