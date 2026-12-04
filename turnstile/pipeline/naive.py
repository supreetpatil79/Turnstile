"""The pipeline people write first, kept as a baseline to measure every fix against.

Per camera, one thread:

    decode a frame (CPU) -> numpy BGR at full size -> YOLO on that one frame -> boxes back to the CPU
    -> Python per-person work -> next frame

No queue, no batching, no shedding. The detector call sits inside the decode loop, so when it is
slow the camera's socket backs up: the frame ledger shows it as received fps below the camera rate
and a capture-to-done lag that only grows. Ultralytics letterboxes on the CPU, copies each frame to
the GPU, and the boxes come back to the CPU, so every frame crosses PCIe twice.

`--hwaccel cuda` swaps in NVDEC but still downloads every frame to host memory: the first fix,
measured on its own.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from . import detect
from .ingest import CameraReader, ReaderOptions
from .ledger import Ledger


class NaiveReader(CameraReader):
    def __init__(self, cam: str, url: str, det: detect.Detector, ledger: Ledger, stop: threading.Event, opts):
        super().__init__(cam, url, self._detect, ledger, stop, opts)
        self.det = det
        self._reformat["format"] = "bgr24"  # what cv2 hands people, and what Ultralytics expects from numpy

    def _detect(self, cam: str, pts_s: float | None, t_decoded: float, t_captured: float, image: Any) -> None:
        t0 = time.perf_counter()
        boxes = self.det([image])[0]
        # the per-frame Python a first version does: foot points of each person, in pixels
        feet = [((x1 + x2) / 2, y2) for x1, _y1, x2, y2 in boxes]
        self.people = len(feet)
        self.ledger.processed_batch([(cam, time.monotonic() - t_captured)], {"infer": time.perf_counter() - t0})


class NoQueue:
    """Naive has no frame queue; this satisfies the runner's queue-depth readout."""

    def qsize(self) -> int:
        return 0


def start_naive_readers(
    urls: dict[str, str], make_detector, ledger: Ledger, stop: threading.Event, opts: ReaderOptions
) -> list[NaiveReader]:
    """`make_detector()` is called once per camera: one model per thread, as a first version has it."""
    readers = [NaiveReader(cam, url, make_detector(), ledger, stop, opts) for cam, url in urls.items()]
    for r in readers:
        r.start()
    return readers
