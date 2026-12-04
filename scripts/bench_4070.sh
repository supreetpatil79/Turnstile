#!/bin/bash
# The RTX 4070 benches on real footage (the six MOT17 static-camera sequences, media/real/): CPU vs NVDEC decode
# (bench_decode.sh), the GPU sweeps (bench_gpu.sh) and TensorRT images/s per batch size (check_gpu.py), with the
# idle GPU measured before and after.  Results in results/ (decode-*, gpu-*, check-gpu.log, gpu-idle-*.json).
# Refuses to start on a VM clock running at the wrong rate (scripts/clock_check.py).
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
python3 scripts/clock_check.py 20 || { echo "VM clock is off; see docs/gpu-4070.md"; exit 1; }
REAL=()
for s in MOT17-04 MOT17-02 MOT17-09 MOT17-03 MOT17-01 MOT17-08; do REAL+=(--clip media/real/${s}_main.mp4); done
for s in MOT17-04 MOT17-02 MOT17-09 MOT17-03 MOT17-01 MOT17-08; do REAL+=(--sub-clip media/real/${s}_sub.mp4); done
date -Is; turnstile gpu-idle --seconds 30 | tee results/gpu-idle-before.json
python scripts/check_gpu.py --engine yolo11n.engine > results/check-gpu.log 2>&1; grep -E 'batch +[0-9]+:' results/check-gpu.log
echo "== bench_decode $(date -Is)"
HWACCEL=cuda MAIN=16,32,48,64 SUB=32,64,96,128 scripts/bench_decode.sh "${REAL[@]}"
echo "== bench_gpu $(date -Is)"
COUNTS=8,16,24,32,48,64,96 scripts/bench_gpu.sh "${REAL[@]}"
date -Is; turnstile gpu-idle --seconds 30 | tee results/gpu-idle-after.json
python3 scripts/clock_check.py 20
echo BENCH_4070_DONE
