#!/bin/bash
# Lane A end-to-end. Re-runnable, but NOTE: step 1 (Leiden) is deliberately guarded —
# Leiden randomises, and the CONTRACT says it runs exactly once. Delete
# data/leiden.parquet by hand if you really mean to re-partition the graph.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LANE=$ROOT/lane_a
DATA=${LANE_A_DATA:-$ROOT/data}
PY=$ROOT/.venv/bin/python

mkdir -p "$DATA"

if [ -f "$DATA/leiden.parquet" ]; then
  echo "== step 1: data/leiden.parquet exists, skipping Leiden (never run it twice)"
else
  echo "== step 1: Leiden over wikidata.lbdb (read-only)"
  "$LANE/run_shell.sh" "$LANE/01_leiden.cypher" "$DATA/leiden.log"
fi

if [ -f "$DATA/edges_directed.parquet" ]; then
  echo "== step 2: data/edges_directed.parquet exists, skipping export"
else
  echo "== step 2: export 766.5M directed edges"
  LBUG_ARGS="-d 8192" "$LANE/run_shell.sh" "$LANE/02_edges.cypher" "$DATA/edges.log"
fi

echo "== step 3: simple undirected projection"
"$PY" "$LANE/03_build_undirected.py"
echo "== step 4: bin-pack communities into 8 shards"
"$PY" "$LANE/04_shard.py"
echo "== step 5: materialise shard_0..shard_7"
"$PY" "$LANE/05_extract_shards.py"
echo "== step 6: sanity checks"
"$PY" "$LANE/06_verify.py"

echo "== step 7: record shell timings"
"$PY" "$LANE/07_record_timings.py"
