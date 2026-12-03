#!/usr/bin/env bash
# Export YOLO11 to ONNX the way DeepStream-Yolo's parser expects. Run on the GPU box, outside the container.
# nvinfer builds the TensorRT engine from the ONNX on first start (minutes) and caches it in /models.
set -euo pipefail
MODEL=${MODEL:-yolo11n}
OUT=${OUT:-$(pwd)/models}
mkdir -p "$OUT"
[ -d DeepStream-Yolo ] || git clone --depth 1 https://github.com/marcoslucianops/DeepStream-Yolo
python3 -m venv .export-venv && . .export-venv/bin/activate
pip install -q ultralytics onnx onnxslim onnxruntime
python - <<PY
from ultralytics import YOLO
YOLO("$MODEL.pt")  # downloads the weights
PY
cp DeepStream-Yolo/utils/export_yolo11.py .
python export_yolo11.py -w "$MODEL.pt" --dynamic --simplify
mv "$MODEL.pt.onnx" "$OUT/$MODEL.onnx"
mv labels.txt "$OUT/labels.txt"
echo "wrote $OUT/$MODEL.onnx and $OUT/labels.txt"
