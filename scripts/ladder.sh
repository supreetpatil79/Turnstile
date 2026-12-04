#!/bin/bash
# Re-run the fix ladder of docs/findings.md section 8.1: each stage's sweep with the code of its own commit,
# checked out in a throw-away worktree, on the six MOT17 clips.  Results in results/ladder/<stage>/.
#   scripts/ladder.sh [STAGE...]          # default: all, a0 .. a8
#   PROFILE=1 scripts/ladder.sh [STAGE...] # profiles instead (scripts/profile_stage.sh), at 8 streams for a0 and
#                                          # 30 for the rest, into results/ladder/profiles/
# Checks the VM clock before and after (scripts/clock_check.py) and refuses to start on a bad one.
set -uo pipefail
cd ~/turnstile
STAGES=(
  "a0-naive           9819a3f 4,8        --arch naive --detector yolo --weights yolo11n.pt --size 1920x1080"
  "a1-batch           6c1a477 4,8,16,30  --arch threads --detector yolo --weights yolo11n.pt --size 1920x1080 --batch 16 --workers 1"
  "a2-gil             522f6a1 4,8,16,30  --arch threads --detector yolo --weights yolo11n.pt --size 1920x1080 --batch 16 --workers 1"
  "a3-nvdec           522f6a1 4,8,16,30  --arch threads --hwaccel cuda --detector yolo --weights yolo11n.pt --size 1920x1080 --batch 16 --workers 1"
  "a4-gpu-resident    a2b91cf 4,8,16,30  --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.pt"
  "a5-tensorrt        a2b91cf 4,8,16,30  --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.engine"
  "a6-matrix-cached   330a513 4,8,16,30  --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.engine"
  "a7-batched-convert ba4274e 4,8,16,30  --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.engine"
  "a8-direct-trt      ee8e06e 4,8,16,30  --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.engine"
)
want=("$@")
mkdir -p results/ladder
python3 scripts/clock_check.py 20 | tee results/ladder/clock-before.txt || { echo "VM clock is off; run wsl --shutdown first"; exit 1; }
for line in "${STAGES[@]}"; do
  read -r name commit cams args <<< "$line"
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " =~ " $name " ]]; then continue; fi
  wt=$(mktemp -d /tmp/ladder-XXXX)
  git worktree add --detach -q "$wt" "$commit"
  echo "=== $name at $commit $(date +%T)"
  # PYTHONPATH puts the stage's package ahead of the editable install of the working tree. The sweep's camera
  # simulators run as `python -m` from the repo root and so use the current code; they are not under test.
  if [ -n "${PROFILE:-}" ]; then
    pcams=30; [ "$name" = a0-naive ] && pcams=8
    # shellcheck disable=SC2086
    PYTHONPATH=$wt PROFDIR=results/ladder/profiles bash scripts/profile_stage.sh "$name-${pcams}cams" "$pcams" $args
  else
    # shellcheck disable=SC2086
    PYTHONPATH=$wt OUTROOT=results/ladder bash scripts/bench_stage.sh "$name" "$cams" $args
    echo "$commit" > "results/ladder/$name/commit.txt"
    (cd /tmp && PYTHONPATH=$wt ~/turnstile/.venv/bin/python -c "import turnstile; print(turnstile.__file__)") >> "results/ladder/$name/commit.txt"
  fi
  git worktree remove --force "$wt"
done
python3 scripts/clock_check.py 20 | tee results/ladder/clock-after.txt
echo LADDER_DONE
