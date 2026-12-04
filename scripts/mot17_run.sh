#!/usr/bin/env bash
# DeepStream (YOLO11 + NvDCF) on each MOT17 train sequence, one container run per sequence, each file played
# once.  Writes results/mot17/NAME/<seq>.tracks.jsonl (tracker output) and <seq>.dets.jsonl (detector output,
# before the tracker), one line per processed frame, for scripts/mot_score.py.
#   scripts/mot17_run.sh NAME POLICY STRIDE [SITE_SUFFIX]      # SITE_SUFFIX "-cal": empty-scene proxy
# Needs scripts/mot17_prepare.py first, and the compose pipeline stopped (it shares the GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; policy=$2; stride=$3; suffix=${4:-}
out=results/mot17/$name
mkdir -p "$out"
echo "scripts/mot17_run.sh $*" > "$out/command.txt"
for mp4 in media/mot17/MOT17-*.mp4; do
  seq=$(basename "$mp4" .mp4)
  rm -f "$out/$seq.tracks.jsonl" "$out/$seq.dets.jsonl"
  docker run --rm --gpus all --name "mot17-$seq" \
    -v "$PWD/models:/models" -v "$PWD/media/mot17:/media/mot17:ro" \
    -v "$PWD/results/mot17/sites:/site:ro" -v "$PWD/$out:/out" \
    floorsense-ds:local --site "/site/$seq$suffix.yaml" --policy "$policy" --stride "$stride" --play-once \
    --box-log "/out/$seq.tracks.jsonl" --det-log "/out/$seq.dets.jsonl" --reports /out/reports.jsonl \
    > "$out/$seq.log" 2>&1
  echo "$seq: $(wc -l < "$out/$seq.tracks.jsonl") processed frames"
done
