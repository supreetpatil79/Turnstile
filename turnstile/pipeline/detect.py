"""Detectors behind one interface: take a batch of RGB frames, return per-frame results.

`cost` is a stand-in for a single GPU when none is available: one batch runs at a time
(a shared lock), and a batch costs `base_ms + per_image_ms * n`. It exists to show how
batching changes throughput; real numbers come from `yolo` on a CUDA box.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any, Protocol


class Detector(Protocol):
    """A batch of images in, one list of person boxes per image out."""

    def __call__(self, images: Sequence[Any]) -> list[Any]: ...


class NullDetector:
    def __call__(self, images: Sequence[Any]) -> list[Any]:
        return [[] for _ in images]


class CostModelDetector:
    _device = threading.Lock()  # one accelerator, shared by every worker

    def __init__(self, base_ms: float, per_image_ms: float):
        self.base = base_ms / 1000
        self.per_image = per_image_ms / 1000

    def __call__(self, images: Sequence[Any]) -> list[Any]:
        with self._device:
            time.sleep(self.base + self.per_image * len(images))
        return [[] for _ in images]


class YoloDetector:
    def __init__(self, weights: str = "yolo11n.pt", device: str | None = None, imgsz: int = 640):
        from ultralytics import YOLO  # optional dependency

        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = YOLO(weights)
        self.device = device
        self.imgsz = imgsz

    def __call__(self, images: Sequence[Any]) -> list[Any]:
        results = self.model.predict(images, classes=[0], imgsz=self.imgsz, device=self.device, verbose=False)
        return [r.boxes.xyxy.cpu().numpy().tolist() for r in results]


def build(name: str, **kw) -> Detector:
    if name == "null":
        return NullDetector()
    if name == "cost":
        return CostModelDetector(kw["cost_base_ms"], kw["cost_per_image_ms"])
    if name == "yolo":
        return YoloDetector(kw.get("weights", "yolo11n.pt"))
    raise ValueError(f"unknown detector {name!r}")
