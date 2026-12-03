"""Experiment: does "compute follows people" keep accuracy while cutting decode and inference?

1. Run the crowd, record every visitor's position at 25 fps.
2. Render all cameras to VBR H.264 (render.py) and read back per-frame packet sizes.
3. For each scheduling policy, decide per camera and per frame what to decode and infer,
   using only the packet sizes (sched/activity.py).
4. Run detection (simulated, at the true positions of inferred frames), per-camera
   tracking and cross-camera fusion on the inferred frames only, at a 5 Hz analytics tick.
5. Score against truth: HOTA / IDF1 / MOTA on the floor, footfall error, and the compute
   each policy spent.

Policies:
    all        standard pipeline: decode every frame, infer every 5th (5 fps per camera)
    keyframes  decode and infer keyframes only (~0.5 fps per camera)
    activity   keyframes while idle, 5 fps while the bitstream says something is moving
    activity+tracks  activity, and a camera stays awake while its tracker holds someone in view
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..analytics.counting import DoorCounter
from ..analytics.fusion import Fusion
from ..analytics.metrics import TrackingEval
from ..analytics.tracker import CameraTracker
from ..sched.activity import CameraScheduler, calibrate_empty
from .crowd import APPEARANCE_DIM, Crowd, CrowdParams
from .layout import mall_atrium
from .render import render_cameras
from .sensors import SensorParams, Sensors

POLICIES = ("all", "keyframes", "activity", "activity+tracks")
FPS = 25
TICK = 5  # frames per analytics tick (5 Hz)


@dataclass
class CameraPlan:
    """What one camera's scheduler decided, frame by frame."""

    infer: np.ndarray  # bool per frame: the detector ran on this frame
    active: np.ndarray  # bool per frame: the scheduler considered the camera active
    decoded: int = 0  # frames decoded, including wake-up bursts


@dataclass
class ScenarioConfig:
    name: str = "busy"
    minutes: float = 6.0
    warmup_min: float = 4.0
    arrivals_per_min: float = 15.0
    seed: int = 11
    noise: float = 3.0


def record(cfg: ScenarioConfig):
    layout = mall_atrium()
    crowd = Crowd(
        layout,
        CrowdParams(arrivals_per_min=cfg.arrivals_per_min, rush=(0.0, 0.0, 1.0)),
        np.random.default_rng(cfg.seed),
    )
    dt = 1 / FPS
    k = 0
    for _ in range(int(cfg.warmup_min * 60 * FPS)):
        crowd.step(k * dt, dt)
        k += 1
    xy_frames: list[np.ndarray] = []
    id_frames: list[np.ndarray] = []
    app: dict[int, np.ndarray] = {}
    for _ in range(int(cfg.minutes * 60 * FPS)):
        crowd.step(k * dt, dt)
        k += 1
        xy, ids = crowd.positions
        xy_frames.append(xy.copy())
        id_frames.append(ids.copy())
        for v in crowd.visitors:
            app.setdefault(v.id, v.appearance)
    return layout, xy_frames, id_frames, app


def simulate_policy(layout, xy_frames, id_frames, app, packets: dict, policy: str, seed: int) -> tuple[dict, dict]:
    """Schedule and analyse together, frame by frame, so tracking can feed back into scheduling.

    policy "activity+tracks": activity, plus a camera stays awake while its tracker holds a confirmed track.
    """
    feedback = policy == "activity+tracks"
    base = "activity" if feedback else policy
    scheds = {
        cam: CameraScheduler(FPS, base, empty_bytes=calibrate_empty(pk["empty_sizes"], pk["empty_keys"]))
        for cam, pk in packets.items()
    }
    n = min(len(xy_frames), min(len(pk["sizes"]) for pk in packets.values()))
    plan = {cam: CameraPlan(np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)) for cam in packets}

    sensors = Sensors(layout.cameras, SensorParams(), np.random.default_rng(seed + 1))
    trackers = {c.name: CameraTracker(c, TICK / FPS) for c in layout.cameras}
    fusion = Fusion("reid")
    ev = TrackingEval()
    est_doors, true_doors = DoorCounter(layout.doors), DoorCounter(layout.doors)

    for f in range(n):
        for cam, sch in scheds.items():
            pk = packets[cam]
            d = sch.on_packet(pk["sizes"][f], pk["keys"][f])
            plan[cam].decoded += d.decode
            plan[cam].infer[f] = d.infer
            plan[cam].active[f] = sch.detector.active or sch.hold
        if f % TICK != TICK - 1:
            continue
        t = f / FPS
        xy, ids = xy_frames[f], id_frames[f]
        true_doors.update(zip(list(ids), xy, strict=True))
        local = []
        for cam in layout.cameras:
            window = plan[cam.name].infer[f - TICK + 1 : f + 1]
            tr = trackers[cam.name]
            if not window.any():
                local += tr.step(None)
            else:
                g = f - TICK + 1 + int(np.flatnonzero(window)[-1])  # latest inferred frame in this tick
                gxy, gids = xy_frames[g], id_frames[g]
                appear = np.array([app[i] for i in gids]) if len(gids) else np.zeros((0, APPEARANCE_DIM))
                local += tr.step(sensors.observe_camera(cam, gxy, gids, appear, TICK / FPS))
            if feedback:
                scheds[cam.name].hold = any(t_.confirmed for t_ in tr.tracks)
        glob = fusion.step(t, local)
        gk, gxy = [x.gid for x in glob], np.array([x.pos for x in glob]).reshape(-1, 2)
        est_doors.update(zip(gk, gxy, strict=True))
        seen = np.zeros(len(xy), dtype=bool)
        for c in layout.cameras:
            if len(xy):
                seen |= c.sees_floor(xy)
        ev.update(list(ids[seen]), xy[seen], gk, gxy)
    true_in, est_in = sum(true_doors.ins.values()), sum(est_doors.ins.values())
    scores = {
        **ev.compute(),
        "footfall_true": true_in,
        "footfall_est": est_in,
        "footfall_error_pct": round(100 * (est_in - true_in) / max(1, true_in), 1),
    }
    return plan, scores


def detector_quality(plan: dict, truth: dict) -> dict:
    """How well bitstream activity matches 'someone is in view', and how fast it wakes."""
    tp = fp = fn = tn = 0
    lat = []
    for cam, p in plan.items():
        people = np.array([len(v) for v in truth[cam]])[: len(p.active)]
        act = p.active[: len(people)]
        occ = people > 0
        tp += int((occ & act).sum())
        fp += int((~occ & act).sum())
        fn += int((occ & ~act).sum())
        tn += int((~occ & ~act).sum())
        starts = np.flatnonzero(occ[1:] & ~occ[:-1]) + 1
        for s0 in starts:
            woke = np.flatnonzero(act[s0:])
            if len(woke):
                lat.append(woke[0] / FPS)
    return {
        "recall_occupied_frames": round(tp / max(1, tp + fn), 3),
        "precision_active_frames": round(tp / max(1, tp + fp), 3),
        "idle_share_of_frames": round((tn + fn) / max(1, tp + fp + fn + tn), 3),
        "wake_latency_s_median": round(float(np.median(lat)), 2) if lat else None,
        "wake_latency_s_p90": round(float(np.percentile(lat, 90)), 2) if lat else None,
        "occupied_share_of_frames": round((tp + fn) / max(1, tp + fp + fn + tn), 3),
    }


def run(cfg: ScenarioConfig, out_dir: Path, reuse: bool = True) -> dict:
    t0 = time.perf_counter()
    layout, xy_frames, id_frames, app = record(cfg)  # deterministic for a given config
    video = out_dir / "video"
    cached = video / "packets.json"
    stamp = video / "scenario.json"
    if reuse and cached.exists() and stamp.exists() and json.loads(stamp.read_text()) == cfg.__dict__:
        rendered = {
            "packets": json.loads(cached.read_text()),
            "truth": json.loads((video / "truth.json").read_text())["visible"],
        }
    else:
        rendered = render_cameras(layout, xy_frames, id_frames, app, video, FPS, seed=cfg.seed, noise=cfg.noise)
        stamp.write_text(json.dumps(cfg.__dict__))
    t_render = time.perf_counter() - t0
    frames_total = sum(len(p["sizes"]) for p in rendered["packets"].values())
    policies: dict[str, dict] = {}
    result: dict = {"scenario": cfg.__dict__, "render_s": round(t_render, 1), "policies": policies}
    for policy in POLICIES:
        plan, scores = simulate_policy(layout, xy_frames, id_frames, app, rendered["packets"], policy, cfg.seed)
        decoded = sum(p.decoded for p in plan.values())
        inferred = sum(int(p.infer.sum()) for p in plan.values())
        policies[policy] = {
            "decoded_pct": round(100 * decoded / frames_total, 1),
            "inferred_pct": round(100 * inferred / frames_total, 2),
            "inferences_per_s": round(inferred / (len(xy_frames) / FPS), 1),
            **scores,
        }
        if policy == "activity+tracks":
            result["activity_detector"] = detector_quality(plan, rendered["truth"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result
