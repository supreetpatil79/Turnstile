#!/usr/bin/env bash
# Export YOLO11 to ONNX the way DeepStream-Yolo's parser expects. Run on the GPU box, outside the container.
# nvinfer builds the TensorRT engine from the ONNX on first start (minutes) and caches it in /models.
#   PYTHON=.venv/bin/python deepstream/export_model.sh   # reuse an env that already has ultralytics and onnx
set -euo pipefail
MODEL=${MODEL:-yolo11n}
OUT=${OUT:-$(pwd)/models}
mkdir -p "$OUT"
[ -d DeepStream-Yolo ] || git clone --depth 1 https://github.com/marcoslucianops/DeepStream-Yolo
if [ -z "${PYTHON:-}" ]; then
  python3 -m venv .export-venv
  .export-venv/bin/pip install -q ultralytics onnx onnxslim onnxruntime
  PYTHON=.export-venv/bin/python
fi
"$PYTHON" - <<PY
from ultralytics import YOLO
YOLO("$MODEL.pt")  # downloads the weights
PY
cp DeepStream-Yolo/utils/export_yolo11.py .
# older exporters write MODEL.pt.onnx, newer ones MODEL.onnx; clear both so a stale file can't be picked up
rm -f "$MODEL.pt.onnx" "$MODEL.onnx"
"$PYTHON" export_yolo11.py -w "$MODEL.pt" --dynamic --simplify
if [ -f "$MODEL.pt.onnx" ]; then mv "$MODEL.pt.onnx" "$OUT/$MODEL.onnx"; else mv "$MODEL.onnx" "$OUT/$MODEL.onnx"; fi
rm -f "$MODEL.onnx.data"   # intermediate weights file some exporters leave; the moved model is self-contained
mv labels.txt "$OUT/labels.txt"
echo "wrote $OUT/$MODEL.onnx and $OUT/labels.txt"
