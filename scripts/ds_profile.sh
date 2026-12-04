#!/usr/bin/env bash
# Profile the running DeepStream pipeline from the host: per-thread CPU (pidstat -t, GStreamer names its
# streaming threads after their element), py-spy record of all threads and of the GIL holder, py-spy dumps.
#   scripts/ds_profile.sh NAME [SECONDS]      -> results/profiles/NAME-*
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; secs=${2:-15}
P=results/profiles; mkdir -p $P
PID=$(docker inspect -f '{{.State.Pid}}' floorsense-pipeline-1)
echo "pidstat -u -t -p $PID 1 $secs; py-spy record --pid $PID --duration $secs (all, --gil); py-spy dump x3" > "$P/$name-commands.txt"
pidstat -u -t -p "$PID" 1 "$secs" > "$P/$name-pidstat.txt" 2>&1 &
sudo .venv/bin/py-spy record --pid "$PID" --duration "$secs" --rate 200 --format raw -o "$P/$name-pyspy-all.txt" --nonblocking >/dev/null 2>&1 &
sudo .venv/bin/py-spy record --pid "$PID" --duration "$secs" --rate 200 --gil --format raw -o "$P/$name-pyspy-gil.txt" --nonblocking >/dev/null 2>&1 &
sleep 2
for i in 1 2 3; do sudo .venv/bin/py-spy dump --pid "$PID" > "$P/$name-pyspy-dump$i.txt" 2>&1 || true; sleep 4; done
wait
.venv/bin/python scripts/analyze_profile.py "$P" "$name"
