#!/usr/bin/env bash
# One DeepStream measurement through the compose stack: (re)start the pipeline with a policy and stride,
# then measure it with scripts/ds_measure.py.  Results in results/ds/NAME/.
#   scripts/ds_run.sh NAME POLICY STRIDE [DURATION_S] [WARMUP_S]
# The cameras and site file must already be up (turnstile building + relay, turnstile site-export).
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; policy=$2; stride=$3; duration=${4:-300}; warmup=${5:-60}
out=results/ds/$name
mkdir -p "$out"
C="docker compose -f deploy/docker-compose.yml"
POLICY=$policy STRIDE=$stride REPORT_S=${REPORT_S:-60} $C up -d --force-recreate pipeline > "$out/up.log" 2>&1
echo "POLICY=$policy STRIDE=$stride $C up -d --force-recreate pipeline; python scripts/ds_measure.py --warmup $warmup --duration $duration" > "$out/command.txt"
python3 scripts/ds_measure.py --warmup "$warmup" --duration "$duration" --out "$out" --label "$name policy=$policy stride=$stride"
$C logs --no-log-prefix pipeline > "$out/pipeline.log" 2>&1
