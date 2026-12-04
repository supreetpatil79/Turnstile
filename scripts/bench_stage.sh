#!/bin/bash
# usage: scripts/bench_stage.sh NAME CAMS [sweep args...]   -> results/A/NAME/ (or $OUTROOT/NAME/){sweep.csv,dmon.log,...}
# Real footage: the six MOT17 static-camera sequences, main stream unless --stream sub is passed.
cd ~/turnstile
export PATH="$HOME/turnstile/.venv/bin:$PATH"
name=$1; cams=$2; shift 2
out=${OUTROOT:-results/A}/$name; mkdir -p "$out"
REAL=()
for s in MOT17-04 MOT17-02 MOT17-09 MOT17-03 MOT17-01 MOT17-08; do REAL+=(--clip media/real/${s}_main.mp4 --sub-clip media/real/${s}_sub.mp4); done
echo "turnstile sweep --cams $cams $* --duration ${DURATION:-45} --warmup ${WARMUP:-15} <6 MOT17 clips>" > "$out/command.txt"
nvidia-smi dmon -s ucm -d 1 -o T > "$out/dmon.log" 2>&1 &
DMON=$!
turnstile sweep --cams "$cams" "$@" "${REAL[@]}" --duration "${DURATION:-45}" --warmup "${WARMUP:-15}" --out "$out" > "$out/run.log" 2>&1
rc=$?
kill $DMON
echo "== $name rc=$rc"; grep '^stages' "$out/run.log" | tail -3; cat "$out/sweep.csv"
