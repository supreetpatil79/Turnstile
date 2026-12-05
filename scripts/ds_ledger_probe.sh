#!/usr/bin/env bash
# Check the pipeline's frame ledger against what really flowed: 9 relay cameras (the site file's minimum), one
# throttled, one stalled, one delayed, cam01 untouched, with every buffer traced at the counting parser, at NVDEC
# and after the tracker. The soaks showed a throttled camera processing more frames than it counted as received;
# this found why (frames without a timestamp, and timestamps by arrival) and checks the fix.
#   scripts/ds_ledger_probe.sh NAME [SECONDS]
#   CAMS=30 scripts/ds_ledger_probe.sh NAME 600   # the soak's 30 cameras and six clips, the same three faults
# Results in results/ledger/NAME/: packets.jsonl, boxes.jsonl, metrics.txt, events.jsonl, check.json.
# Stops the compose pipeline (port 9108, the GPU) and needs the building's ports free (no soak running).
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; secs=${2:-220}; cams=${CAMS:-9}
clips=(MOT17-04 MOT17-02)
[ "$cams" -gt 9 ] && clips=(MOT17-04 MOT17-02 MOT17-09 MOT17-03 MOT17-01 MOT17-08)
CLIPS=()
for s in "${clips[@]}"; do
  CLIPS+=(--clip "media/real/${s}_main.mp4" --sub-clip "media/real/${s}_sub.mp4")
done
out=results/ledger/$name
rm -rf "$out"; mkdir -p "$out"
echo "CAMS=$cams scripts/ds_ledger_probe.sh $*" > "$out/command.txt"
T=.venv/bin/turnstile
cat > "$out/schedule.json" <<'EOF'
[{"at": 60, "for": 60, "fault": "bandwidth", "mbps": 0.3, "cams": ["cam02"]},
 {"at": 140, "for": 10, "fault": "stall", "cams": ["cam03"]},
 {"at": 170, "for": 20, "fault": "latency", "ms": 300, "cams": ["cam04"]}]
EOF
docker compose -f deploy/docker-compose.yml stop pipeline > /dev/null 2>&1 || true
docker rm -f ds-ledger > /dev/null 2>&1 || true
pids=()
cleanup() {
  docker logs ds-ledger > "$out/pipeline.log" 2>&1 || true
  docker rm -f ds-ledger > /dev/null 2>&1 || true
  kill "${pids[@]}" 2>/dev/null || true
}
trap cleanup EXIT
$T building --cams "$cams" "${CLIPS[@]}" > "$out/building.log" 2>&1 &
pids+=($!)
sleep 8
$T relay --listen 9554 --bind 0.0.0.0 --upstream-port 8554 --schedule "$out/schedule.json" \
  --events "$out/events.jsonl" > "$out/relay.log" 2>&1 &
pids+=($!)
$T site-export --host host.docker.internal --port 9554 --cams "$cams" --out "$out/site.yaml" > /dev/null
docker run -d --name ds-ledger --gpus all --add-host host.docker.internal:host-gateway -p 9108:9108 \
  -v "$PWD/models:/models" -v "$PWD/$out:/out" floorsense-ds:local --site /out/site.yaml --policy all --stride 1 \
  --reports /out/reports.jsonl --box-log /out/boxes.jsonl --packet-log /out/packets.jsonl > /dev/null
sleep "$secs"
curl -s localhost:9108/metrics > "$out/metrics.txt"
docker stop -t 10 ds-ledger > /dev/null
.venv/bin/python scripts/ledger_check.py "$out" | tee "$out/check.json"
