"""Build a TensorRT engine for the person detector, on the GPU it will run on.

python scripts/export_trt.py --weights yolo11n.pt --batch 32 --imgsz 384 640

TensorRT 11 builds strongly typed networks only (no FP16 builder flag), so Ultralytics first
converts the ONNX to FP16 with NVIDIA ModelOpt: install `nvidia-modelopt[onnx]` alongside tensorrt.
"""

import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="yolo11n.pt")
ap.add_argument("--batch", type=int, default=32, help="max batch; the engine accepts 1..batch")
ap.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], help="h w; 640x360 substream padded to 384")
ap.add_argument("--int8", action="store_true", help="INT8 (needs calibration data, see Ultralytics docs)")
a = ap.parse_args()

path = YOLO(a.weights).export(
    format="engine", quantize=8 if a.int8 else 16, dynamic=True, batch=a.batch, imgsz=a.imgsz, device=0
)
print(path)
