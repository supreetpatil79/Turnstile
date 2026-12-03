"""Compute follows people: schedule decode and inference per camera from the compressed bitstream.

In VBR H.264/H.265 (what recorders use for substreams) a P-frame's size tracks how much
changed since the previous frame. An empty corridor compresses to almost nothing; a person
walking through it does not. That signal is free: it is read from packet sizes before any
decoding.

ActivityDetector  per camera, causal: is something moving right now?
CameraScheduler   per camera: what to decode and what to run the detector on, per frame

Idle cameras decode and infer keyframes only (one frame per GOP, ~0.5 fps at a 2 s GOP).
A camera is active while the bitstream shows motion or while the tracker holds someone in its
view (`hold`, set by the caller): motion wakes a camera, people keep it awake.
When activity starts mid-GOP the frame cannot be decoded on its own (P-frames reference
earlier frames), so the scheduler keeps the current GOP's compressed packets (a few KB
when idle) and, on wake-up, decodes that backlog in a burst to reach the current frame.
Detection starts at the frame activity was seen, not at the next keyframe.

Pure Python, no video library: the same objects drive the simulation experiment and the
DeepStream pad probes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ActivityParams:
    window_s: float = 60.0  # idle baseline is a low percentile of recent idle P-frame sizes
    baseline_pct: float = 30.0
    ratio_on: float = 1.8  # smoothed size / baseline to wake up
    hold_s: float = 4.0  # stay active this long after the last hot frame
    min_bytes: float = 24.0  # floor for the baseline, so a near-empty stream is not hair-trigger
    smooth: float = 0.5  # EWMA weight of the newest frame


def calibrate_empty(sizes: list[int], keys: list[bool]) -> float:
    """Empty-scene level from frames recorded while the building is closed: median P-frame size."""
    p = [s for s, k in zip(sizes, keys, strict=True) if not k]
    return float(np.median(p)) if p else 0.0


class ActivityDetector:
    """`empty_bytes`: the camera's P-frame size for an empty scene, learned when the building is
    closed. Without it the detector fails open (always active) until it has seen enough idle
    frames: a busy camera must never teach itself that busy is normal."""

    def __init__(self, fps: float, p: ActivityParams | None = None, empty_bytes: float | None = None):
        self.p = p or ActivityParams()
        self.fps = fps
        self.idle_sizes: deque = deque(maxlen=int(self.p.window_s * fps))
        self.calibrated = empty_bytes is not None
        self.baseline = max(self.p.min_bytes, empty_bytes) if empty_bytes else self.p.min_bytes
        self.ewma = 0.0
        self.active = not self.calibrated
        self.n = 0
        self._last_hot = -(10**9)
        self._active_since = 0
        self._empty = self.baseline

    def update(self, size: int, is_key: bool) -> bool:
        self.n += 1
        if is_key:
            return self.active  # keyframe size says nothing about motion
        self.ewma = size if self.ewma == 0 else self.p.smooth * size + (1 - self.p.smooth) * self.ewma
        if not self.calibrated:
            return True  # fail open
        if not self.active:
            # slow drift (lighting, noise at night) is learned only from frames already judged idle,
            # and never above 1.5x the calibrated empty level
            self.idle_sizes.append(size)
            if self.n % 25 == 0 and len(self.idle_sizes) >= 250:
                learned = float(np.percentile(self.idle_sizes, self.p.baseline_pct))
                self.baseline = max(self.p.min_bytes, min(learned, 1.5 * self._empty))
        ratio = self.ewma / self.baseline
        if ratio >= self.p.ratio_on:
            if not self.active:
                self._active_since = self.n
            self.active = True
            self._last_hot = self.n
        elif self.active and self.n - self._last_hot > self.p.hold_s * self.fps:
            self.active = False
        return self.active


@dataclass
class Decision:
    decode: int = 0  # frames decoded because of this packet (a wake-up burst decodes the GOP backlog)
    infer: bool = False


@dataclass
class CameraScheduler:
    """policy: 'all' (decode everything, infer every `stride`-th frame: the standard pipeline),
    'keyframes' (decode and infer keyframes only), 'activity' (keyframes when idle, full rate when active)."""

    fps: float
    policy: str = "activity"
    stride: int = 5  # active inference every 5th frame = 5 fps at 25 fps
    params: ActivityParams = field(default_factory=ActivityParams)
    empty_bytes: float | None = None  # calibrated empty-scene P-frame size

    def __post_init__(self):
        self.detector = ActivityDetector(self.fps, self.params, self.empty_bytes)
        self.backlog = 0  # P-frames since the last keyframe that were not decoded
        self.full = False  # currently decoding every frame
        self.since_infer = 10**9
        # set by the tracker: someone is being tracked in this view. People standing still barely
        # change the bitstream; the tracker knows they are there, so it keeps the camera awake.
        self.hold = False

    def on_packet(self, size: int, is_key: bool) -> Decision:
        if self.policy == "activity":
            active = self.detector.update(size, is_key) or self.hold
        else:
            active = self.policy == "all"
        self.since_infer += 1
        if is_key:
            self.backlog = 0
            self.full = active
            self.since_infer = 0
            return Decision(decode=1, infer=True)
        if not active:
            self.full = False
            self.backlog += 1
            return Decision()
        decode = 1
        if not self.full:  # waking mid-GOP: decode the backlog to reach this frame
            decode += self.backlog
            self.backlog = 0
            self.full = True
            self.since_infer = self.stride  # infer now
        infer = self.since_infer >= self.stride
        if infer:
            self.since_infer = 0
        return Decision(decode=decode, infer=infer)
