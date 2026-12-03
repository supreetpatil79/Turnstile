#!/usr/bin/env bash
# Compute follows people: the same building at three levels of traffic, three scheduling policies each.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MIN=${MINUTES:-6}
for sc in "busy 15" "quiet 3" "night 0.5"; do
  set -- $sc
  $PY -m turnstile schedule-eval --name "$1" --arrivals "$2" --minutes "$MIN" --warmup-min 4 2>&1 | tail -7
done
