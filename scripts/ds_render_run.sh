#!/usr/bin/env bash
# DeepStream on a rendered schedule-eval scenario (results/schedule-<name>): one real-time pass over its clips
# with the empty-scene calibration from the render, measured like ds_run.sh, and the pass's footfall compared
# with the scenario's ground truth.  Results in results/ds/NAME/ (summary.json, reports.jsonl, footfall.json).
#   scripts/ds_render_run.sh NAME SCENARIO_DIR POLICY [STRIDE]
# Stops the compose pipeline first (port 9108 and the GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; scen=$2; policy=$3; stride=${4:-5}
out=results/ds/$name
rm -rf "$out"; mkdir -p "$out"
echo "scripts/ds_render_run.sh $*" > "$out/command.txt"
.venv/bin/turnstile site-export --from-render "$scen/video" --path-prefix /media/world --out "$out/site.yaml" > /dev/null
docker compose -f deploy/docker-compose.yml stop pipeline > /dev/null 2>&1 || true
docker rm -f ds-render > /dev/null 2>&1 || true
trap 'docker logs ds-render > "$out/pipeline.log" 2>&1 || true' EXIT  # keep the log even if a step fails
docker run -d --name ds-render --gpus all -p 9108:9108 \
  -v "$PWD/models:/models" -v "$PWD/$scen/video:/media/world:ro" -v "$PWD/$out:/out" \
  floorsense-ds:local --site /out/site.yaml --policy "$policy" --stride "$stride" --play-once --realtime \
  --reports /out/reports.jsonl > /dev/null
python3 scripts/ds_measure.py --container ds-render --warmup "${WARMUP:-20}" --duration "${DURATION:-300}" \
  --out "$out" --label "$name policy=$policy stride=$stride"
docker wait ds-render > /dev/null
python3 - "$scen/result.json" "$out/reports.jsonl" <<'PY' | tee "$out/footfall.json"
import json, sys
truth = json.load(open(sys.argv[1]))["policies"]["all"]["footfall_true"]
reports = [json.loads(line) for line in open(sys.argv[2])]
est = sum(r["footfall_in_total"] for r in reports)
print(json.dumps({"footfall_true": truth, "footfall_est": est, "reports": len(reports),
                  "footfall_error_pct": round(100 * (est - truth) / max(1, truth), 1)}))
PY
