"""Evaluation commands: accuracy against ground truth, scheduling policies, recount audits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ._common import print_table

ANALYTICS_COLS = (
    "footfall_error_pct",
    "occupancy_mape_pct",
    "queue_len_mae",
    "queue_time_median_abs_err_s",
    "queue_time_littles_abs_err_s",
    "ids_per_visitor",
)
TRACKING_COLS = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "MODA", "ID_switches")
SCHEDULE_COLS = ("decoded_pct", "inferred_pct", "inferences_per_s", "HOTA", "IDF1", "MOTA", "footfall_error_pct")


def cmd_analytics(args: argparse.Namespace) -> None:
    from ..world.sensors import SensorParams
    from ..world.simulate import SimConfig, simulate, write

    cfg = SimConfig(
        minutes=args.minutes,
        report_min=args.report_min,
        seed=args.seed,
        tick_hz=args.hz,
        sensors=SensorParams(reid_noise=args.reid_noise),
    )
    result = simulate(cfg)
    out_dir = Path(args.out or f"results/analytics-{int(time.time())}")
    write(result, out_dir)
    print(f"\n{result['visitors']} visitors, {result['detections']:,} detections, coverage {result['coverage']}\n")
    print_table([{"estimator": k, **v} for k, v in result["scores"].items()], ANALYTICS_COLS, "estimator", width=30)
    print("\nfloor-plane tracking (1 m match, scored where a camera can see):")
    print_table([{"estimator": k, **v} for k, v in result["tracking"].items()], TRACKING_COLS, "estimator", width=12)
    print(f"wrote {out_dir}")


def cmd_schedule_eval(args: argparse.Namespace) -> None:
    from ..world.schedule_eval import ScenarioConfig
    from ..world.schedule_eval import run as run_eval

    cfg = ScenarioConfig(
        name=args.name,
        minutes=args.minutes,
        warmup_min=args.warmup_min,
        arrivals_per_min=args.arrivals,
        seed=args.seed,
        noise=args.noise,
    )
    out = Path(args.out or f"results/schedule-{args.name}")
    result = run_eval(cfg, out)
    print(f"\nscenario {args.name}: {args.arrivals}/min arrivals, {args.minutes} min, render {result['render_s']} s")
    print_table([{"policy": k, **v} for k, v in result["policies"].items()], SCHEDULE_COLS, "policy", width=20)
    print("activity detector:", result["activity_detector"])
    print(f"wrote {out}")


def cmd_audit(args: argparse.Namespace) -> None:
    from ..audit import audit_files

    print(json.dumps(audit_files(Path(args.live), Path(args.recount), args.quantile), indent=1))


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("analytics", help="footfall, queue and identity accuracy against synthetic ground truth")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--report-min", type=float, default=15.0)
    p.add_argument("--hz", type=float, default=5.0, help="analytics frames per second per camera")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reid-noise", type=float, default=0.18, help="embedding noise; higher = weaker ReID model")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_analytics)

    p = sub.add_parser("schedule-eval", help="scheduling policies vs accuracy, on rendered video")
    p.add_argument("--name", default="busy")
    p.add_argument("--minutes", type=float, default=6.0)
    p.add_argument("--warmup-min", type=float, default=4.0)
    p.add_argument("--arrivals", type=float, default=15.0, help="visitors per minute")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--noise", type=float, default=3.0, help="sensor noise, 8-bit levels")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_schedule_eval)

    p = sub.add_parser("audit", help="error bands for live reports from a full-rate recount of the recordings")
    p.add_argument("--live", required=True, help="live reports (JSON lines)")
    p.add_argument("--recount", required=True, help="reports from the recordings re-run with --policy all")
    p.add_argument("--quantile", type=float, default=90.0)
    p.set_defaults(fn=cmd_audit)
