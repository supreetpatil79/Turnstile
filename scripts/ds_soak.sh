#!/usr/bin/env bash
# Soak the DeepStream pipeline: `turnstile soak` brings up the building (the six MOT17 clips) and the fault relay
# on :9554 and injects its fault schedule, while the compose pipeline reads the relay cameras and is scored through
# its /metrics. Results in results/soak/NAME/ (report.json, snapshots.jsonl, events.jsonl, schedule.json).
#   scripts/ds_soak.sh NAME HOURS [CAMS] [POLICY] [STRIDE]
# The compose stack (Prometheus, Grafana, DCGM, MQTT) should be up; the pipeline is (re)started here.
# DROP_ON_LATENCY=1 in the environment runs the pipeline with nvurisrcbin's default (A/B runs only);
# MEAN_GAP=S sets the mean seconds between faults (default 120).
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; hours=$2; cams=${3:-30}; policy=${4:-all}; stride=${5:-1}
out=results/soak/$name
mkdir -p "$out"
T=.venv/bin/turnstile
echo "DROP_ON_LATENCY=${DROP_ON_LATENCY:-0} MEAN_GAP=${MEAN_GAP:-120} scripts/ds_soak.sh $*" > "$out/command.txt"
python3 scripts/clock_check.py 20 | tee "$out/clock-before.txt" || { echo "VM clock is off"; exit 1; }
# a VM restart ends the run; the same boot id at both ends shows there was none
vm() { echo "boot_id $(cat /proc/sys/kernel/random/boot_id) booted $(uptime -s) at $(date -u '+%F %T') UTC"; }
echo "start $(vm)" > "$out/vm.txt"
CLIPS=()
for s in MOT17-04 MOT17-02 MOT17-09 MOT17-03 MOT17-01 MOT17-08; do
  CLIPS+=(--clip "media/real/${s}_main.mp4" --sub-clip "media/real/${s}_sub.mp4")
done
# the previous run's pipeline, if still up, would be sampled as this run's first process and counted as a
# restart (it was, twice: p99s of 4.7 s and 5.0 s from processes whose cameras had gone)
docker compose -f deploy/docker-compose.yml rm -sf pipeline > /dev/null 2>&1
$T site-export --host host.docker.internal --port 9554 --cams "$cams" --out site/site.yaml > /dev/null
$T soak --cams "$cams" --hours "$hours" --mean-gap "${MEAN_GAP:-120}" --stream sub --external-metrics http://localhost:9108/metrics \
  --out "$out" "${CLIPS[@]}" > "$out/soak.log" 2>&1 &
soak=$!
sleep 5  # the relay is listening; the pipeline connects within the soak's fault-free first minute
POLICY=$policy STRIDE=$stride DROP_ON_LATENCY=${DROP_ON_LATENCY:-0} docker compose -f deploy/docker-compose.yml up -d --force-recreate pipeline \
  > "$out/up.log" 2>&1
echo "soak pid $soak, pipeline POLICY=$policy STRIDE=$stride, until $(date -d "+$hours hours" '+%F %T %Z')"
wait $soak
docker compose -f deploy/docker-compose.yml logs --no-log-prefix pipeline > "$out/pipeline.log" 2>&1 || true
python3 scripts/clock_check.py 20 | tee "$out/clock-after.txt" || true
echo "end   $(vm)" >> "$out/vm.txt"  # a restart kills this script: no end line, no report.json
cat "$out/report.json"
