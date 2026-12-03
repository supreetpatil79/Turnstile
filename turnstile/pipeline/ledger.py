"""Frame ledger.

Every frame a camera produces ends in exactly one bucket:

    processed      went through detection
    skipped        dropped on purpose (sampling, keyframe-only decode)
    dropped_queue  shed because the inference queue was full
    dropped_stale  shed because it was too old (since capture) by the time a worker got to it
    lost_upstream  never reached us: gaps in PTS, or camera offline

Invariant: received + lost_upstream == expected, and
received == processed + skipped + dropped_queue + dropped_stale + in_flight.

The ledger also accumulates per-stage time (decode, convert, queue wait, inference) so a
run can say where the time went, not just that frames went missing.

Multi-process pipelines keep a ledger per decoder process; `drain()` hands the deltas to
the parent, which `merge()`s them.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

OUTCOMES = ("processed", "skipped", "dropped_queue", "dropped_stale", "lost_upstream")


@dataclass
class CamStats:
    received: int = 0
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(OUTCOMES, 0))
    latencies: deque = field(default_factory=lambda: deque(maxlen=5000))  # capture -> processed, seconds
    reconnects: int = 0
    lag_s: float = 0.0
    stage_s: dict[str, float] = field(default_factory=dict)  # stage -> total seconds
    stage_frames: int = 0
    # live-edge tracking, reset on every reconnect: the smallest (wall - pts) seen is
    # the live edge; anything above it is how far decode trails the camera
    edge: float | None = None
    last_pts: float | None = None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


class Ledger:
    def __init__(self, nominal_fps: float):
        self.fps = nominal_fps
        self.interval = 1.0 / nominal_fps
        self._lock = threading.Lock()
        self._cams: dict[str, CamStats] = {}
        self._pipeline_stage_s: dict[str, float] = {}  # worker-side stages, not per camera
        self._pipeline_batches = 0
        self._pipeline_batch_frames = 0
        self.t0 = time.monotonic()

    def _cam(self, cam: str) -> CamStats:
        s = self._cams.get(cam)
        if s is None:
            s = self._cams[cam] = CamStats()
        return s

    # --- ingest side -------------------------------------------------------

    def received(self, cam: str, pts_s: float | None, now: float, gaps_are_skips: bool = False) -> float:
        """Record a decoded frame; return its estimated capture time (live edge + pts) on our clock."""
        with self._lock:
            s = self._cam(cam)
            s.received += 1
            if pts_s is None:
                return now
            if s.last_pts is not None:
                missing = round((pts_s - s.last_pts) / self.interval) - 1
                if missing > 0:
                    s.counts["skipped" if gaps_are_skips else "lost_upstream"] += missing
            s.last_pts = pts_s
            offset = now - pts_s
            s.edge = offset if s.edge is None else min(s.edge, offset)
            s.lag_s = offset - s.edge
            return s.edge + pts_s

    def outage(self, cam: str, seconds: float) -> None:
        """Camera was unreachable for `seconds`; charge the frames it would have sent."""
        with self._lock:
            s = self._cam(cam)
            s.counts["lost_upstream"] += round(seconds * self.fps)
            s.reconnects += 1
            s.edge = s.last_pts = None

    def mark(self, cam: str, outcome: str, n: int = 1) -> None:
        with self._lock:
            self._cam(cam).counts[outcome] += n

    def add_stages(self, cam: str, stage_s: dict[str, float], frames: int) -> None:
        with self._lock:
            s = self._cam(cam)
            for k, v in stage_s.items():
                s.stage_s[k] = s.stage_s.get(k, 0.0) + v
            s.stage_frames += frames

    # --- worker side -------------------------------------------------------

    def processed(self, cam: str, latency_s: float) -> None:
        with self._lock:
            s = self._cam(cam)
            s.counts["processed"] += 1
            s.latencies.append(latency_s)

    def processed_batch(self, items: list[tuple[str, float]], stage_s: dict[str, float]) -> None:
        """One inference batch: (cam, capture->done latency) per frame, plus worker stage times."""
        with self._lock:
            for cam, lat in items:
                s = self._cam(cam)
                s.counts["processed"] += 1
                s.latencies.append(lat)
            for k, v in stage_s.items():
                self._pipeline_stage_s[k] = self._pipeline_stage_s.get(k, 0.0) + v
            self._pipeline_batches += 1
            self._pipeline_batch_frames += len(items)

    # --- cross-process -----------------------------------------------------

    def drain(self) -> dict:
        """Return and zero the ingest-side deltas (called in a decoder process)."""
        with self._lock:
            out = {}
            for name, s in self._cams.items():
                out[name] = {
                    "received": s.received,
                    "counts": s.counts,
                    "reconnects": s.reconnects,
                    "lag_s": s.lag_s,
                    "stage_s": s.stage_s,
                    "stage_frames": s.stage_frames,
                }
                s.received, s.reconnects, s.stage_frames = 0, 0, 0
                s.counts = dict.fromkeys(OUTCOMES, 0)
                s.stage_s = {}
            return out

    def merge(self, delta: dict) -> None:
        with self._lock:
            for name, d in delta.items():
                s = self._cam(name)
                s.received += d["received"]
                s.reconnects += d["reconnects"]
                s.lag_s = d["lag_s"]
                s.stage_frames += d["stage_frames"]
                for k, v in d["counts"].items():
                    s.counts[k] += v
                for k, v in d["stage_s"].items():
                    s.stage_s[k] = s.stage_s.get(k, 0.0) + v

    # --- reporting ---------------------------------------------------------

    def reset(self) -> None:
        """Zero counters after warm-up, keeping live-edge state."""
        with self._lock:
            for s in self._cams.values():
                s.received = 0
                s.counts = dict.fromkeys(OUTCOMES, 0)
                s.latencies.clear()
                s.reconnects = 0
                s.stage_s = {}
                s.stage_frames = 0
            self._pipeline_stage_s = {}
            self._pipeline_batches = self._pipeline_batch_frames = 0
            self.t0 = time.monotonic()

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = time.monotonic() - self.t0
            cams: dict[str, dict[str, Any]] = {}
            all_lat: list[float] = []
            stage_tot: dict[str, float] = {}
            stage_frames = 0
            for name, s in sorted(self._cams.items()):
                c = dict(s.counts)
                settled = c["processed"] + c["skipped"] + c["dropped_queue"] + c["dropped_stale"]
                lat = list(s.latencies)
                all_lat.extend(lat)
                for k, v in s.stage_s.items():
                    stage_tot[k] = stage_tot.get(k, 0.0) + v
                stage_frames += s.stage_frames
                cams[name] = {
                    "received": s.received,
                    **c,
                    "in_flight": s.received - settled,
                    "reconnects": s.reconnects,
                    "lag_s": round(s.lag_s, 3),
                    "p50_ms": _ms(_pct(lat, 0.50)),
                    "p99_ms": _ms(_pct(lat, 0.99)),
                }
            totals: dict[str, Any] = {
                k: sum(v[k] for v in cams.values()) for k in ("received", *OUTCOMES, "in_flight", "reconnects")
            }
            expected = totals["received"] + totals["lost_upstream"]
            totals.update(
                elapsed_s=round(elapsed, 2),
                processed_fps=round(totals["processed"] / elapsed, 1) if elapsed else 0.0,
                received_fps=round(totals["received"] / elapsed, 1) if elapsed else 0.0,
                processed_pct=round(100 * totals["processed"] / expected, 1) if expected else None,
                max_lag_s=max((v["lag_s"] for v in cams.values()), default=0.0),
                p50_ms=_ms(_pct(all_lat, 0.50)),
                p99_ms=_ms(_pct(all_lat, 0.99)),
            )
            # per-frame cost of each ingest stage, and worker-side cost per batch
            stages = (
                {f"{k}_ms_per_frame": round(1000 * v / stage_frames, 3) for k, v in stage_tot.items()}
                if stage_frames
                else {}
            )
            if self._pipeline_batches:
                stages.update(
                    {
                        f"{k}_ms_per_batch": round(1000 * v / self._pipeline_batches, 3)
                        for k, v in self._pipeline_stage_s.items()
                    }
                )
                stages["mean_batch"] = round(self._pipeline_batch_frames / self._pipeline_batches, 2)
            return {"cams": cams, "totals": totals, "stages": stages}


def _ms(v: float | None) -> float | None:
    return None if v is None else round(v * 1000, 1)


def format_table(snap: dict) -> str:
    cols = (
        "received",
        "processed",
        "skipped",
        "dropped_queue",
        "dropped_stale",
        "lost_upstream",
        "in_flight",
        "lag_s",
        "p50_ms",
        "p99_ms",
    )
    head = f"{'cam':<8}" + "".join(f"{c:>14}" for c in cols)
    lines = [head, "-" * len(head)]
    for name, row in snap["cams"].items():
        lines.append(f"{name:<8}" + "".join(f"{_fmt(row[c]):>14}" for c in cols))
    t = snap["totals"]
    lines.append("-" * len(head))
    lines.append(
        f"total: {t['processed_fps']} fps processed / {t['received_fps']} fps decoded, "
        f"{t['processed_pct']}% of expected frames processed, max lag {t['max_lag_s']}s, "
        f"p50 {t['p50_ms']}ms p99 {t['p99_ms']}ms"
    )
    if snap.get("stages"):
        lines.append("stages: " + ", ".join(f"{k} {v}" for k, v in snap["stages"].items()))
    return "\n".join(lines)


def _fmt(v) -> str:
    return "-" if v is None else str(v)
