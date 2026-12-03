"""Soak test: run the whole stack for hours under a random, reproducible fault schedule.

    building (N emulated cameras) -> relay (network faults) -> pipeline (+ dashboard)

Faults:
    down       link cut           (relay)       5-60 s
    stall      link frozen        (relay)       2-15 s
    bandwidth  link congested     (relay)       10-120 s at 0.3-1.0x the stream bitrate
    latency    slow hop           (relay)       30-300 s of 50-300 ms
    reboot     camera power-cycle (process kill) 20-90 s

Every 10 s a snapshot (cumulative ledger, memory, threads, file handles) is appended to
snapshots.jsonl. The report attributes each interval's losses to the faults active in it;
loss in a clean interval is "unexplained" and is the number that has to be zero.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from .pipeline.monitor import Monitor
from .pipeline.run import Config, Pipeline, config_dict
from .sim.building import Building
from .sim.relay import Relay

log = logging.getLogger("turnstile.soak")

FAULTS = {
    "down": (0.25, (5, 60)),
    "stall": (0.20, (2, 15)),
    "bandwidth": (0.20, (10, 120)),
    "latency": (0.15, (30, 300)),
    "reboot": (0.20, (20, 90)),
}
TAIL_S = 15.0  # losses up to this long after a fault ends are still charged to it (reconnect, catch-up)
LOSS_KEYS = ("lost_upstream", "dropped_queue", "dropped_stale")


def make_schedule(cams: list[str], hours: float, mean_gap_s: float, seed: int, stream_mbps: float, warmup_s: float = 60.0) -> list[dict]:
    rng = random.Random(seed)
    kinds, weights = zip(*((k, w) for k, (w, _) in FAULTS.items()))
    t, end, out = warmup_s, hours * 3600, []
    while True:
        t += rng.expovariate(1 / mean_gap_s)
        if t >= end:
            return out
        kind = rng.choices(kinds, weights)[0]
        lo, hi = FAULTS[kind][1]
        spec = {"at": round(t, 1), "for": round(rng.uniform(lo, hi), 1), "fault": kind}
        spec["cams"] = "*" if kind in ("bandwidth", "latency") and rng.random() < 0.15 else rng.sample(cams, k=1 if rng.random() < 0.8 else min(3, len(cams)))
        if kind == "bandwidth":
            spec["mbps"] = round(stream_mbps * rng.uniform(0.3, 1.0), 2)
        if kind == "latency":
            spec["ms"] = rng.randint(50, 300)
        out.append(spec)


class Rebooter(threading.Thread):
    def __init__(self, building: Building, schedule: list[dict], t0: float, events: Path, stop: threading.Event):
        super().__init__(name="rebooter", daemon=True)
        self.b, self.stop, self.t0, self.events = building, stop, t0, events
        self.timeline: list[tuple[float, str, dict]] = []
        for spec in schedule:
            if spec["fault"] == "reboot":
                self.timeline += [(spec["at"], "start", spec), (spec["at"] + spec["for"], "end", spec)]
        self.timeline.sort(key=lambda x: x[0])

    def run(self) -> None:
        for at, kind, spec in self.timeline:
            if self.stop.wait(max(0.0, self.t0 + at - time.monotonic())):
                return
            for cam in spec["cams"]:
                i = int(cam[3:]) - 1
                (self.b.kill_camera if kind == "start" else self.b.restart_camera)(i)
            rec = {"t": round(time.monotonic() - self.t0, 3), "wall": round(time.time(), 3), "event": f"fault_{kind}", **spec}
            with self.events.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            log.info("%s", json.dumps(rec))


def soak(building: Building, cfg_factory, hours: float, out_dir: Path, seed: int = 1, mean_gap_s: float = 120.0,
         stream_mbps: float = 3.0, relay_port: int = 9554, stream: str = "main", dashboard_port: int | None = 8088) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    events = out_dir / "events.jsonl"
    events.write_text("")
    cams = list(building.urls())
    schedule = make_schedule(cams, hours, mean_gap_s, seed, stream_mbps)
    (out_dir / "schedule.json").write_text(json.dumps(schedule, indent=1))

    stop = threading.Event()
    relay = Relay(relay_port, ("127.0.0.1", building.rtsp_port), [s for s in schedule if s["fault"] != "reboot"], events)
    threading.Thread(target=lambda: asyncio.run(relay.serve()), name="relay", daemon=True).start()
    time.sleep(0.5)
    t0 = relay.t0  # schedule times are relative to this
    Rebooter(building, schedule, t0, events, stop).start()

    cfg: Config = cfg_factory(building.urls(port=relay_port, stream=stream))
    pipe = Pipeline(cfg)
    if dashboard_port:
        Monitor(pipe, dashboard_port, events)
    (out_dir / "config.json").write_text(json.dumps({"hours": hours, "seed": seed, "mean_gap_s": mean_gap_s, "faults": len(schedule),
                                                       "stream": stream, "pipeline": config_dict(cfg)}, indent=1, default=str))
    log.info("soak: %d cameras, %.2f h, %d scheduled faults -> %s", len(cams), hours, len(schedule), out_dir)

    procs = [psutil.Process()] + ([psutil.Process(p.pid) for p in pipe.pool.procs] if pipe.pool else [])
    end = t0 + hours * 3600
    snaps = (out_dir / "snapshots.jsonl").open("a")
    try:
        while time.monotonic() < end:
            time.sleep(min(10.0, max(0.0, end - time.monotonic())))
            snap = pipe.ledger.snapshot()
            rec = {
                "t": round(time.monotonic() - t0, 2),
                "wall": round(time.time(), 2),
                "cams": {c: {k: r[k] for k in ("received", "processed", "skipped", *LOSS_KEYS, "reconnects", "lag_s")} for c, r in snap["cams"].items()},
                "p99_ms": snap["totals"]["p99_ms"],
                "rss_mb": round(sum(p.memory_info().rss for p in procs) / 2**20, 1),
                "threads": sum(p.num_threads() for p in procs),
                "fds": sum(p.num_fds() for p in procs),
                "stages": snap.get("stages", {}),
            }
            snaps.write(json.dumps(rec) + "\n")
            snaps.flush()
    except KeyboardInterrupt:
        log.info("interrupted; writing report")
    finally:
        stop.set()
        pipe.close()
        snaps.close()
    report = summarize(out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return out_dir


def _faults_by_cam(schedule: list[dict], cams: list[str]) -> dict[str, list[tuple[float, float, str]]]:
    out: dict[str, list[tuple[float, float, str]]] = {c: [] for c in cams}
    for s in schedule:
        targets = cams if s["cams"] == "*" else s["cams"]
        for c in targets:
            if c in out:
                out[c].append((s["at"], s["at"] + s["for"] + TAIL_S, s["fault"]))
    return out


def summarize(out_dir: Path, fps: float = 25.0) -> dict:
    schedule = json.loads((out_dir / "schedule.json").read_text())
    rows = [json.loads(line) for line in (out_dir / "snapshots.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) < 2:
        return {"error": "not enough snapshots"}
    cams = sorted(rows[-1]["cams"])
    windows = _faults_by_cam(schedule, cams)
    explained: dict[str, dict[str, int]] = {}
    unexplained: dict[str, int] = dict.fromkeys(cams, 0)
    unexplained_intervals: list[dict] = []
    for prev, cur in zip(rows, rows[1:]):
        a, b = prev["t"], cur["t"]
        for cam in cams:
            p, c = prev["cams"].get(cam), cur["cams"].get(cam)
            if not p or not c:
                continue
            lost = sum(c[k] - p[k] for k in LOSS_KEYS)
            if lost <= 0:
                continue
            active = [kind for (s, e, kind) in windows[cam] if s < b and e > a]
            if active:
                for kind in set(active):
                    explained.setdefault(kind, {}).setdefault(cam, 0)
                    explained[kind][cam] += lost
            else:
                unexplained[cam] += lost
                unexplained_intervals.append({"cam": cam, "t": [a, b], "frames": lost,
                                              **{k: c[k] - p[k] for k in LOSS_KEYS}})

    # recovery overhead: for single-camera cuts and reboots, how much video was lost beyond the fault itself
    recovery = []
    times = [r["t"] for r in rows]
    for spec in schedule:
        if spec["fault"] not in ("down", "reboot") or spec["cams"] == "*" or len(spec["cams"]) != 1:
            continue
        cam, start, end = spec["cams"][0], spec["at"], spec["at"] + spec["for"]
        # an earlier fault on this camera that is still being charged would be counted as this one's overhead
        if any(o is not spec and (o["cams"] == "*" or cam in o["cams"]) and o["at"] < start and o["at"] + o["for"] + TAIL_S > start
               for o in schedule):
            continue
        if any(o is not spec and (o["cams"] == "*" or cam in o["cams"]) and start <= o["at"] < end + TAIL_S for o in schedule):
            continue
        i0 = max((i for i, t in enumerate(times) if t <= start), default=None)
        i1 = min((i for i, t in enumerate(times) if t >= end + TAIL_S), default=None)
        if i0 is None or i1 is None or cam not in rows[i0]["cams"]:
            continue
        lost = sum(rows[i1]["cams"][cam][k] - rows[i0]["cams"][cam][k] for k in LOSS_KEYS)
        recovery.append({"fault": spec["fault"], "cam": cam, "for_s": spec["for"], "lost_s": round(lost / fps, 1),
                         "overhead_s": round(lost / fps - spec["for"], 1)})

    last = rows[-1]
    totals = {k: sum(last["cams"][c][k] for c in cams) for k in ("received", "processed", "skipped", *LOSS_KEYS, "reconnects")}
    expected = totals["received"] + totals["lost_upstream"]

    # leak check: slope of memory / threads / fds after the first 10 minutes
    steady = [r for r in rows if r["t"] > 600] or rows
    hours = np.array([r["t"] / 3600 for r in steady])

    def slope(key: str) -> float | None:
        if len(steady) < 3 or np.ptp(hours) == 0:
            return None
        return round(float(np.polyfit(hours, [r[key] for r in steady], 1)[0]), 2)

    return {
        "duration_h": round(last["t"] / 3600, 3),
        "cameras": len(cams),
        "faults_scheduled": len([s for s in schedule if s["at"] < last["t"]]),
        "frames": totals,
        "processed_pct": round(100 * totals["processed"] / expected, 3) if expected else None,
        "loss_by_fault": {k: sum(v.values()) for k, v in explained.items()},
        "recovery_overhead_s": {
            k: {"median": round(float(np.median([r["overhead_s"] for r in recovery if r["fault"] == k])), 1),
                "max": max(r["overhead_s"] for r in recovery if r["fault"] == k),
                "n": sum(1 for r in recovery if r["fault"] == k)}
            for k in ("down", "reboot") if any(r["fault"] == k for r in recovery)
        },
        "unexplained_loss_frames": sum(unexplained.values()),
        "unexplained_by_cam": {c: n for c, n in unexplained.items() if n},
        "unexplained_intervals": unexplained_intervals[:50],
        "rss_mb": {"start": steady[0]["rss_mb"], "end": last["rss_mb"], "slope_mb_per_h": slope("rss_mb")},
        "threads": {"start": steady[0]["threads"], "end": last["threads"], "slope_per_h": slope("threads")},
        "fds": {"start": steady[0]["fds"], "end": last["fds"], "slope_per_h": slope("fds")},
        "max_p99_ms": max((r["p99_ms"] or 0) for r in rows),
    }
