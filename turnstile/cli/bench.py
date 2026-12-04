"""Bench commands: simulated cameras, the fault relay, pipeline runs, sweeps and soaks."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import signal
import time
from pathlib import Path

from ..pipeline.run import run
from ..sim import clips
from ..sim.building import Building
from ..sim.relay import Relay, load_schedule
from ._common import DEFAULT_CLIP, add_clip_args, add_pipeline_args, building, pipeline_config, print_table

log = logging.getLogger(__name__)

SWEEP_COLS = (
    "received_fps",
    "processed_fps",
    "processed_pct",
    "dropped_queue",
    "dropped_stale",
    "lost_upstream",
    "max_lag_s",
    "p50_ms",
    "p99_ms",
    "cpu_pct_avg",
    "gpu_pct_avg",
    "nvdec_pct_avg",
)


def cmd_clip(args: argparse.Namespace) -> None:
    out = Path(args.out)
    size, rate = clips.SUB if args.sub else clips.MAIN
    if args.src:
        clips.from_video(Path(args.src), out, seconds=args.seconds, size=size, bitrate=rate)
    else:
        clips.synthetic(out, seconds=args.seconds or 30, size=size, bitrate=rate)
    print(out)


def cmd_building(args: argparse.Namespace) -> None:
    with building(args, args.cams) as b:
        for cam, url in [*b.urls().items(), *b.urls(stream="sub").items()]:
            print(cam, url)
        signal.sigwait({signal.SIGINT, signal.SIGTERM})


def cmd_relay(args: argparse.Namespace) -> None:
    schedule = load_schedule(Path(args.schedule) if args.schedule else None)
    events = Path(args.events) if args.events else None
    relay = Relay(args.listen, (args.upstream_host, args.upstream_port), schedule, events, bind=args.bind)
    asyncio.run(relay.serve())


def cmd_run(args: argparse.Namespace) -> None:
    suffix = "_sub" if args.stream == "sub" else ""
    urls = {
        Building.cam_name(i): f"rtsp://{args.host}:{args.port}/{Building.cam_name(i)}{suffix}" for i in range(args.cams)
    }
    out = Path(args.out) if args.out else Path(f"results/run-{args.cams}cams-{int(time.time())}.json")
    snap = run(
        pipeline_config(args, urls),
        args.duration,
        args.warmup,
        out=out,
        dashboard_port=args.dashboard,
        events=Path(args.events) if args.events else None,
    )
    print(json.dumps(snap["totals"], indent=2))
    print(f"wrote {out}")


def cmd_sweep(args: argparse.Namespace) -> None:
    out_dir = Path(args.out or f"results/sweep-{int(time.time())}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (int(c) for c in args.cams.split(",")):
        log.info("=== %d cameras ===", n)
        with building(args, n) as b:
            urls = b.urls(port=args.port, stream=args.stream)
            snap = run(
                pipeline_config(args, urls),
                args.duration,
                args.warmup,
                report_every_s=args.duration,
                out=out_dir / f"{n:02d}cams.json",
            )
        rows.append({"cams": n, **{k: snap["totals"].get(k) for k in SWEEP_COLS}})
        time.sleep(1)
    with (out_dir / "sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("cams", *SWEEP_COLS))
        w.writeheader()
        w.writerows(rows)
    print_table(rows, SWEEP_COLS, key="cams")
    print(f"wrote {out_dir}/sweep.csv")


def cmd_gpu_idle(args: argparse.Namespace) -> None:
    """What the GPU does with no pipeline running (a desktop on the same GPU is not idle)."""
    from ..pipeline.gpustats import GpuSampler

    s = GpuSampler.start_default()
    time.sleep(args.seconds)
    s.stop()
    print(json.dumps({"seconds": args.seconds, "samples": len(s.samples), **s.summary()}))


def cmd_soak(args: argparse.Namespace) -> None:
    from ..soak import soak

    out_dir = Path(args.out or f"results/soak-{int(time.time())}")
    with building(args, args.cams) as b:
        soak(
            b,
            lambda urls: pipeline_config(args, urls),
            args.hours,
            out_dir,
            seed=args.seed,
            mean_gap_s=args.mean_gap,
            stream_mbps=0.5 if args.stream == "sub" else 3.0,
            stream=args.stream,
            dashboard_port=args.dashboard,
            external_metrics=args.external_metrics,
        )
    print((out_dir / "report.json").read_text())


def cmd_soak_report(args: argparse.Namespace) -> None:
    from ..soak import summarize

    report = summarize(Path(args.dir))
    (Path(args.dir) / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("clip", help="make a CCTV-profile clip (synthetic, or re-encode real footage)")
    p.add_argument("--src", help="real video to re-encode; omit for a synthetic pattern")
    p.add_argument("--sub", action="store_true", help="substream profile (640x360, 512 kbit/s)")
    p.add_argument("--seconds", type=int)
    p.add_argument("--out", default=str(DEFAULT_CLIP))
    p.set_defaults(fn=cmd_clip)

    p = sub.add_parser("building", help="run a simulated building: N cameras, main + substreams")
    p.add_argument("--cams", type=int, default=8)
    add_clip_args(p)
    p.set_defaults(fn=cmd_building)

    p = sub.add_parser("relay", help="fault-injecting RTSP relay in front of the recorder")
    p.add_argument("--listen", type=int, default=9554)
    p.add_argument("--bind", default="127.0.0.1", help="0.0.0.0 to serve a pipeline in a container or on another box")
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=8554)
    p.add_argument("--schedule", help="JSON fault schedule")
    p.add_argument("--events", help="append fault events as JSON lines here")
    p.set_defaults(fn=cmd_relay)

    p = sub.add_parser("run", help="run the bench pipeline against a building")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--out")
    p.add_argument("--dashboard", type=int, metavar="PORT", help="serve the live ledger dashboard on this port")
    p.add_argument("--events", help="relay event log to overlay on the dashboard")
    add_pipeline_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("sweep", help="the pipeline across camera counts, one building per count")
    p.add_argument("--cams", default="1,2,4,8,16", help="comma-separated camera counts")
    p.add_argument("--out")
    add_clip_args(p)
    add_pipeline_args(p)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("gpu-idle", help="GPU SM / NVDEC utilisation with nothing of ours running (the baseline)")
    p.add_argument("--seconds", type=float, default=30.0)
    p.set_defaults(fn=cmd_gpu_idle)

    p = sub.add_parser("soak", help="long run under a random fault schedule, with a loss and leak report")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mean-gap", type=float, default=120.0, help="mean seconds between faults")
    p.add_argument("--dashboard", type=int, default=8088, metavar="PORT")
    p.add_argument(
        "--external-metrics",
        metavar="URL",
        help="score a pipeline already reading from the relay through its /metrics (e.g. DeepStream)",
    )
    p.add_argument("--out")
    add_clip_args(p)
    add_pipeline_args(p)
    p.set_defaults(fn=cmd_soak)

    p = sub.add_parser("soak-report", help="re-summarise a soak directory")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_soak_report)
