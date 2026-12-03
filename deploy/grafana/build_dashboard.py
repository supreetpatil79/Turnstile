"""Generate the Grafana dashboard JSON (python3 deploy/grafana/build_dashboard.py)."""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}


def ts(title, exprs, x, y, w=12, h=8, unit="short", stack=False, legend="{{cam}}"):
    targets = [
        {"datasource": DS, "expr": e, "legendFormat": lf, "refId": chr(65 + i)} for i, (e, lf) in enumerate(exprs)
    ]
    return {
        "type": "timeseries",
        "title": title,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {"stacking": {"mode": "normal" if stack else "none"}, "fillOpacity": 30 if stack else 0},
            },
            "overrides": [],
        },
    }


def stat(title, expr, x, y, unit="short", w=6, h=4, decimals=1):
    return {
        "type": "stat",
        "title": title,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"datasource": DS, "expr": expr, "refId": "A"}],
        "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals}, "overrides": []},
    }


F = "turnstile_frames_total"
intended = (
    f'sum(rate(turnstile_received_frames_total[5m])) + sum(rate({F}{{outcome="lost_upstream"}}[5m]))'
    f' - sum(rate({F}{{outcome="skipped"}}[5m]))'
)
panels = [
    stat(
        "Frames meant for detection, processed",
        f'100 * sum(rate({F}{{outcome="processed"}}[5m])) / ({intended})',
        0,
        0,
        "percent",
        decimals=2,
    ),
    stat("Cameras active now", "sum(turnstile_camera_active)", 6, 0, decimals=0),
    stat("GPU utilisation", "avg(DCGM_FI_DEV_GPU_UTIL)", 12, 0, "percent"),
    stat("NVDEC utilisation", "avg(DCGM_FI_DEV_DEC_UTIL)", 18, 0, "percent"),
    ts("Where frames went (frames/s)", [(f"sum by (outcome) (rate({F}[1m]))", "{{outcome}}")], 0, 4, stack=True),
    ts(
        "Detector frames/s per camera (compute follows people)",
        [(f'rate({F}{{outcome="processed"}}[1m])', "{{cam}}")],
        12,
        4,
    ),
    ts("Camera activity (1 = something moving)", [("turnstile_camera_active", "{{cam}}")], 0, 12, stack=True),
    ts(
        "Lost upstream per camera (frames/min)", [(f'60 * rate({F}{{outcome="lost_upstream"}}[1m])', "{{cam}}")], 12, 12
    ),
    ts(
        "GPU and NVDEC",
        [("avg(DCGM_FI_DEV_GPU_UTIL)", "GPU %"), ("avg(DCGM_FI_DEV_DEC_UTIL)", "NVDEC %")],
        0,
        20,
        unit="percent",
    ),
    ts("Latency p99 (ms)", [("turnstile_latency_p99_ms", "p99")], 12, 20, unit="ms"),
    ts("Footfall in per door (last 15 min)", [("increase(turnstile_footfall_in_total[15m])", "{{door}}")], 0, 28),
    ts("Reconnects per camera", [("increase(turnstile_reconnects_total[15m])", "{{cam}}")], 12, 28),
]
dash = {
    "title": "FloorSense pipeline",
    "uid": "floorsense",
    "schemaVersion": 39,
    "refresh": "5s",
    "time": {"from": "now-1h", "to": "now"},
    "panels": panels,
    "tags": ["floorsense"],
}
out = Path(__file__).with_name("dashboards") / "floorsense.json"
out.write_text(json.dumps(dash, indent=1))
print(out)
