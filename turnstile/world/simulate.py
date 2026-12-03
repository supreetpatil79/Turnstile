"""Run the synthetic building and score the analytics against ground truth.

One crowd, one set of detections, three estimators side by side:

    per_camera  each camera counts on its own and the building adds them up
                (what you get with no cross-camera identity)
    position    cross-camera fusion by floor position only
    reid        fusion by position + appearance embeddings

Every `report_min` minutes each estimator emits the report FloorSense would publish
(footfall per door, occupancy, queue length, time in queue), and the truth is computed
from true positions with the same counting code.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..analytics.counting import DoorCounter, ZoneDwell
from ..analytics.fusion import Fusion
from ..analytics.metrics import TrackingEval
from ..analytics.tracker import CameraTracker, TrackerParams
from .crowd import Crowd, CrowdParams
from .layout import Layout, mall_atrium
from .sensors import SensorParams, Sensors

log = logging.getLogger(__name__)

ESTIMATORS = ("per_camera", "position", "reid")


@dataclass
class SimConfig:
    minutes: float = 60.0
    tick_hz: float = 5.0  # analytics rate: frames per second each camera is sampled at
    report_min: float = 15.0
    seed: int = 7
    crowd: CrowdParams = field(default_factory=CrowdParams)
    sensors: SensorParams = field(default_factory=SensorParams)
    tracker: TrackerParams = field(default_factory=TrackerParams)


class Measures:
    """Running measures for one estimator (or the truth) over a report window."""

    def __init__(self, layout: Layout):
        self.layout = layout
        self.doors = DoorCounter(layout.doors)
        self.queue = ZoneDwell(layout.zones[layout.queue_zone])
        self.occ: list[int] = []
        self.qlen: list[int] = []

    def update(self, t: float, keys: list, xy: np.ndarray) -> None:
        self.doors.update(zip(keys, xy, strict=True))
        self.qlen.append(self.queue.update(t, keys, xy))
        inside: np.ndarray = (
            (xy[:, 0] > 0) & (xy[:, 0] < self.layout.width) & (xy[:, 1] > 0) & (xy[:, 1] < self.layout.depth)
            if len(xy)
            else np.zeros(0, dtype=bool)
        )
        self.occ.append(int(np.sum(inside)))

    def report(self, window_start_min: float, window_min: float) -> dict:
        ins, outs = self.doors.take()
        littles = self.queue.littles_wait()
        waits = self.queue.take()
        occ, ql = self.occ, self.qlen
        self.occ, self.qlen = [], []
        return {
            "window_start_min": window_start_min,
            "window_min": window_min,
            "footfall_in": ins,
            "footfall_out": outs,
            "footfall_in_total": sum(ins.values()),
            "occupancy_mean": round(float(np.mean(occ)), 1) if occ else 0.0,
            "occupancy_peak": int(max(occ)) if occ else 0,
            "queue_len_mean": round(float(np.mean(ql)), 2) if ql else 0.0,
            "queue_len_max": int(max(ql)) if ql else 0,
            "queue_time_median_s": round(float(np.median(waits)), 1) if waits else None,
            "queue_time_p90_s": round(float(np.percentile(waits, 90)), 1) if waits else None,
            "queue_time_mean_s": round(float(np.mean(waits)), 1) if waits else None,
            "queue_time_littles_s": round(littles, 1) if littles else None,
            "queue_visits": len(waits),
        }


def simulate(cfg: SimConfig, layout: Layout | None = None, progress: bool = True) -> dict:
    layout = layout or mall_atrium()
    dt = 1.0 / cfg.tick_hz
    crowd = Crowd(layout, cfg.crowd, np.random.default_rng(cfg.seed))
    sensors = Sensors(layout.cameras, cfg.sensors, np.random.default_rng(cfg.seed + 1))
    trackers = {c.name: CameraTracker(c, dt, cfg.tracker) for c in layout.cameras}
    fusions = {"position": Fusion("position"), "reid": Fusion("reid")}
    measures = {name: Measures(layout) for name in ("truth", *ESTIMATORS)}
    evals = {name: TrackingEval() for name in ESTIMATORS}
    reports: list[dict] = []

    n_ticks = int(cfg.minutes * 60 * cfg.tick_hz)
    per_report = int(cfg.report_min * 60 * cfg.tick_hz)
    wall0 = time.perf_counter()
    det_count = 0
    for k in range(n_ticks):
        t = k * dt
        crowd.step(t, dt)
        xy, ids = crowd.positions
        measures["truth"].update(t, list(ids), xy)
        seen = np.zeros(len(xy), dtype=bool)
        for c in layout.cameras:
            seen |= c.sees_floor(xy) if len(xy) else seen
        gt_keys, gt_xy = list(ids[seen]), xy[seen]

        dets = sensors.observe(xy, ids, crowd.appearance(ids), dt)
        local = []
        for cam, tr in trackers.items():
            det_count += len(dets[cam])
            local += tr.step(dets[cam])

        local_keys, local_xy = [(lt.cam, lt.id) for lt in local], np.array([lt.pos for lt in local]).reshape(-1, 2)
        measures["per_camera"].update(t, local_keys, local_xy)
        evals["per_camera"].update(gt_keys, gt_xy, local_keys, local_xy)
        for name, fu in fusions.items():
            g = fu.step(t, local)
            g_keys, g_xy = [x.gid for x in g], np.array([x.pos for x in g]).reshape(-1, 2)
            measures[name].update(t, g_keys, g_xy)
            evals[name].update(gt_keys, gt_xy, g_keys, g_xy)

        if (k + 1) % per_report == 0:
            start = (k + 1 - per_report) * dt / 60
            row = {name: m.report(start, cfg.report_min) for name, m in measures.items()}
            reports.append(row)
            if progress:
                counts = " | ".join(f"{name} {row[name]['footfall_in_total']:4d}" for name in ("truth", *ESTIMATORS))
                log.info("t=%5.1f min, in building %3d, footfall: %s", (k + 1) * dt / 60, len(crowd.visitors), counts)

    visitors = crowd.finished + crowd.visitors
    return {
        "config": {**asdict(cfg), "cameras": len(layout.cameras)},
        "coverage": layout.coverage(),
        "visitors": len(visitors),
        "detections": det_count,
        "sim_wall_s": round(time.perf_counter() - wall0, 1),
        "reports": reports,
        "scores": score(reports, fusions, visitors, sum(tr.confirmed_total for tr in trackers.values())),
        "tracking": {name: ev.compute() for name, ev in evals.items()},
    }


def score(reports: list[dict], fusions: dict[str, Fusion], visitors, per_camera_tracks: int) -> dict:
    out = {}
    truth_in = sum(r["truth"]["footfall_in_total"] for r in reports)
    for name in ESTIMATORS:
        est_in = sum(r[name]["footfall_in_total"] for r in reports)
        per_window = [
            abs(r[name]["footfall_in_total"] - r["truth"]["footfall_in_total"])
            / max(1, r["truth"]["footfall_in_total"])
            for r in reports
        ]
        q_err = [abs(r[name]["queue_len_mean"] - r["truth"]["queue_len_mean"]) for r in reports]
        occ_err = [
            abs(r[name]["occupancy_mean"] - r["truth"]["occupancy_mean"]) / max(1.0, r["truth"]["occupancy_mean"])
            for r in reports
        ]
        wait_err = [
            abs(r[name]["queue_time_median_s"] - r["truth"]["queue_time_median_s"])
            for r in reports
            if r[name]["queue_time_median_s"] is not None and r["truth"]["queue_time_median_s"] is not None
        ]
        littles_err = [
            abs(r[name]["queue_time_littles_s"] - r["truth"]["queue_time_mean_s"])
            for r in reports
            if r[name]["queue_time_littles_s"] is not None and r["truth"]["queue_time_mean_s"] is not None
        ]
        s = {
            "footfall_in": est_in,
            "footfall_in_truth": truth_in,
            "footfall_error_pct": round(100 * (est_in - truth_in) / max(1, truth_in), 1),
            "footfall_window_mape_pct": round(100 * float(np.mean(per_window)), 1) if per_window else None,
            "occupancy_mape_pct": round(100 * float(np.mean(occ_err)), 1) if occ_err else None,
            "queue_len_mae": round(float(np.mean(q_err)), 2) if q_err else None,
            "queue_time_median_abs_err_s": round(float(np.mean(wait_err)), 1) if wait_err else None,
            "queue_time_littles_abs_err_s": round(float(np.mean(littles_err)), 1) if littles_err else None,
        }
        if name in fusions:
            s.update(_identity(fusions[name], visitors))
        else:
            s["identities"] = per_camera_tracks
            s["ids_per_visitor"] = round(per_camera_tracks / max(1, len(visitors)), 2)
        out[name] = s
    return out


def _identity(fu: Fusion, visitors) -> dict:
    """How many identities each true visitor was split into, and how pure identities are."""
    tracks = [g for g in fu.all_tracks() if len(g.history) >= 5]
    owner: Counter[int] = Counter()
    purity = []
    for g in tracks:
        gt = {k: v for k, v in g.gt.items() if k >= 0}
        if not gt:
            continue
        top, n = max(gt.items(), key=lambda kv: kv[1])
        owner[top] += 1
        purity.append(n / sum(g.gt.values()))
    seen = [v.id for v in visitors if owner[v.id]]
    return {
        "identities": len(tracks),
        "ids_per_visitor": round(float(np.mean([owner[i] for i in seen])), 2) if seen else None,
        "identity_purity": round(float(np.mean(purity)), 3) if purity else None,
    }


def write(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=float))
    # the payload that actually leaves the building: one report per window, reid estimator only
    with (out_dir / "uplink.jsonl").open("w") as f:
        for r in result["reports"]:
            f.write(json.dumps(r["reid"], separators=(",", ":")) + "\n")
