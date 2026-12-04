#!/usr/bin/env bash
# The 4070 milestone: same sweeps as bench_decode.sh, with NVDEC and TensorRT.
# Prereqs: scripts/check_gpu.py passes; engine built with scripts/export_trt.py.
# Usage: scripts/bench_gpu.sh [extra sweep args]   e.g. --clip real_main.mp4 --sub-clip real_sub.mp4
# sweep.csv carries gpu_pct_avg / nvdec_pct_avg from NVML; record `turnstile gpu-idle` alongside.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ENGINE=${ENGINE:-yolo11n.engine}
COUNTS=${COUNTS:-8,16,24,32,48,64}
COMMON=(--duration "${DURATION:-30}" --warmup 10 --size 640x384 "$@")   # extra args, e.g. --clip/--sub-clip

run() { local name=$1; shift; echo "== $name"; $PY -m turnstile sweep "${COMMON[@]}" "$@" --out "results/gpu-$name" > "results/gpu-$name.log" 2>&1; cat "results/gpu-$name/sweep.csv"; }

# 1. decode only: where does NVDEC top out?
run nvdec-main-null     --cams "$COUNTS" --arch cuda --detector null
run nvdec-sub-null      --cams "$COUNTS" --arch cuda --detector null --stream sub
# 2. detector batch size at a fixed camera count
for b in 1 4 8 16 32; do
  run "trt-sub-30cams-b$b" --cams 30 --arch cuda --stream sub --detector trt --weights "$ENGINE" --batch "$b" --workers 1
done
# 3. the target: 30 cameras live, full analytics rate, through the fault relay
run trt-sub-scale       --cams "$COUNTS" --arch cuda --stream sub --detector trt --weights "$ENGINE" --batch 16 --workers 1
