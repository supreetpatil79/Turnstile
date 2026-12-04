#!/bin/bash
# usage: scripts/profile_stage.sh NAME CAMS [sweep args...]  -> ${PROFDIR:-results/profiles}/NAME.{nsys-rep,txt}, NAME-pyspy*
cd ~/turnstile
export PATH="$HOME/turnstile/.venv/bin:$PATH"
name=$1; cams=$2; shift 2
P=${PROFDIR:-results/profiles}; mkdir -p "$P"
REAL=()
for s in MOT17-04 MOT17-02 MOT17-09 MOT17-03 MOT17-01 MOT17-08; do REAL+=(--clip media/real/${s}_main.mp4 --sub-clip media/real/${s}_sub.mp4); done
# the entry script, not `-m turnstile`: with -m the repo root goes first on sys.path and a PYTHONPATH that points
# at another checkout (scripts/ladder.sh) is ignored
ARGS=(.venv/bin/turnstile sweep --cams "$cams" "$@" "${REAL[@]}" --duration 40 --warmup 15 --out "$P/$name-run")
echo "nsys profile -t cuda,nvtx,osrt --delay 25 --duration 20 python ${ARGS[*]}" > "$P/$name-commands.txt"
# 1. nsys: CUDA API, kernels, memcpy, OS runtime, over 20 s of steady state
nsys profile -t cuda,nvtx,osrt --delay 25 --duration 20 --force-overwrite true -o "$P/$name" \
  .venv/bin/python "${ARGS[@]}" > "$P/$name-nsys.log" 2>&1
nsys stats -q --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,osrt_sum \
  --format csv --output "$P/$name" "$P/$name.nsys-rep" >> "$P/$name-nsys.log" 2>&1
# 2. py-spy: record all threads (sampling, native frames off) and only the GIL holder; plus dumps
.venv/bin/python "${ARGS[@]}" > "$P/$name-pyspy-run.log" 2>&1 &
PID=$!
sleep 25
pidstat -u -t -p $PID 1 15 > "$P/$name-pidstat.txt" 2>&1 &
echo "pidstat -u -t -p $PID 1 15" >> "$P/$name-commands.txt"
echo "py-spy record --pid $PID --duration 15 --format raw / --gil; py-spy dump --pid $PID x3" >> "$P/$name-commands.txt"
sudo .venv/bin/py-spy record --pid $PID --duration 15 --rate 200 --format raw -o "$P/$name-pyspy-all.txt" --nonblocking >/dev/null 2>&1 &
sudo .venv/bin/py-spy record --pid $PID --duration 15 --rate 200 --gil --format raw -o "$P/$name-pyspy-gil.txt" --nonblocking >/dev/null 2>&1 &
sleep 3
for i in 1 2 3; do sudo .venv/bin/py-spy dump --pid $PID > "$P/$name-pyspy-dump$i.txt" 2>&1; sleep 4; done
wait
.venv/bin/python scripts/analyze_profile.py "$P" "$name"
