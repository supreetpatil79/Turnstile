"""Audited counts: every live number carries an error bar learned from nightly recounts.

Live reports come from the scheduled pipeline (compute follows people). Overnight, the same
pipeline re-runs the day's recordings with `--policy all`: every camera at full rate, no
shortcuts. Pairing the two, window by window, measures what the live shortcuts cost. The
error band is a high quantile of the recent relative differences, and each live report is
published with it:

    footfall_in_total: 412, band ±3.1% (p90 of the last 7 days of recounts)

This measures what scheduling and live-only failures (a stalled camera, a dropped link the
recorder still captured) cost; the detector's own error is measured separately, against
ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KEYS = ("footfall_in_total", "occupancy_mean", "queue_len_mean")


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pair(live: list[dict], recount: list[dict], tolerance_s: float = 60.0) -> list[tuple[dict, dict]]:
    """Match windows by start time."""
    by_start = sorted(recount, key=lambda r: r["window_start"])
    out = []
    for lr in live:
        best = min(by_start, key=lambda r: abs(r["window_start"] - lr["window_start"]), default=None)
        if best is not None and abs(best["window_start"] - lr["window_start"]) <= tolerance_s:
            out.append((lr, best))
    return out


def bands(pairs: list[tuple[dict, dict]], q: float = 90.0) -> dict:
    """Per metric: the q-th percentile of |live - recount| / recount, and the mean signed bias."""
    out = {}
    for k in KEYS:
        rel = [
            (lv[k] - rc[k]) / max(1.0, abs(rc[k]))
            for lv, rc in pairs
            if lv.get(k) is not None and rc.get(k) is not None
        ]
        if rel:
            out[k] = {
                "band_pct": round(100 * float(np.percentile(np.abs(rel), q)), 2),
                "bias_pct": round(100 * float(np.mean(rel)), 2),
                "windows": len(rel),
            }
    return out


def annotate(report: dict, band: dict) -> dict:
    """Attach the error band to a live report."""
    out = dict(report)
    out["audit"] = {
        k: {"value": report.get(k), "band_pct": b["band_pct"], "bias_pct": b["bias_pct"], "windows": b["windows"]}
        for k, b in band.items()
        if k in report
    }
    return out


def audit_files(live_path: Path, recount_path: Path, q: float = 90.0) -> dict:
    live, recount = _load(live_path), _load(recount_path)
    pairs = pair(live, recount)
    b = bands(pairs, q)
    worst = sorted(pairs, key=lambda p: -abs(p[0]["footfall_in_total"] - p[1]["footfall_in_total"]))[:5]
    return {
        "windows_live": len(live),
        "windows_recount": len(recount),
        "paired": len(pairs),
        "quantile": q,
        "bands": b,
        "worst_footfall_windows": [
            {"window_start": lv["window_start"], "live": lv["footfall_in_total"], "recount": rc["footfall_in_total"]}
            for lv, rc in worst
        ],
    }
