#!/bin/bash
# Lane A — drive the ladybug shell over the wikidata DB in READ-ONLY mode.
# Usage: ./run_shell.sh <cypher-file> <log-file>
#
# The shell reads statements from stdin (the `-i` init-script path leaves it in
# interactive mode and hangs), so we pipe the script in. `-s` disables query stats
# and `-b` disables the progress bar so the log stays parseable.
set -euo pipefail

LBUG=${LBUG:-/Users/zach/Dev/ladybug/build/relwithdebinfo/tools/shell/lbug}
DB=${DB:-/Users/zach/Dev/wikidata-scale-test/wikidata.lbdb}

SCRIPT=$1
LOG=$2

echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) START $SCRIPT" >>"$LOG"
START=$(python3 -c 'import time;print(time.time())')
"$LBUG" "$DB" -r -s -b ${LBUG_ARGS:-} <"$SCRIPT" >>"$LOG" 2>&1
END=$(python3 -c 'import time;print(time.time())')
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) DONE $SCRIPT" >>"$LOG"
python3 -c "print('WALL_SECONDS %.3f' % ($END - $START))" | tee -a "$LOG"
