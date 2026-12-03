#!/usr/bin/env bash
# Decode-architecture comparison: how many cameras each ingest design sustains, no detector.
# Usage: scripts/bench_decode.sh [extra sweep args]   (results in results/decode-<name>/)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MAIN=${MAIN:-16,24,32,40,48}
SUB=${SUB:-16,32,48,64,96}
COMMON=(--detector null --duration "${DURATION:-20}" --warmup 5 "$@")

run() { local name=$1; shift; echo "== $name"; $PY -m turnstile sweep "${COMMON[@]}" "$@" --out "results/decode-$name" > "results/decode-$name.log" 2>&1; cut -d, -f1-4,6-12 "results/decode-$name/sweep.csv"; }

run main-threads-auto   --cams "$MAIN"
run main-threads-dt2    --cams "$MAIN" --decode-threads 2
run main-procs6-dt2     --cams "$MAIN" --decode-threads 2 --arch procs --procs 6
run main-threads-hw     --cams "$MAIN" --hwaccel "${HWACCEL:-videotoolbox}"
run sub-threads-dt1     --cams "$SUB"  --stream sub --decode-threads 1
run sub-procs6-dt1      --cams "$SUB"  --stream sub --decode-threads 1 --arch procs --procs 6
