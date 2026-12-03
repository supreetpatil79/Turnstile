"""turnstile: every frame accounted for.

Video pipeline
    clip          make a CCTV-profile clip (synthetic, or re-encode real footage)
    building      run a simulated building: N cameras, main + substreams, until Ctrl-C
    relay         fault-injecting relay in front of the recorder (:9554)
    run           run the pipeline against a building (optionally with a live dashboard)
    sweep         start a building per camera count, run, tabulate
    soak          hours-long run under a random fault schedule, with a loss/leak report
    soak-report   re-summarise a soak directory
    site-export   write the building as a site file for the DeepStream app

Analytics and planning
    analytics     synthetic building with ground truth: footfall, queues, cross-camera identity
    schedule-eval compute follows people: bitstream-driven scheduling vs accuracy, on rendered video
    audit         error bands for live reports, from a full-rate recount of the recordings
    budget        bandwidth, storage and cost for a site
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import signal
import time
from pathlib import Path

from .pipeline.ingest import ReaderOptions
from .pipeline.run import Config, run
from .sim import clips
from .sim.building import Building
from .sim.relay import Relay, load_schedule

DEFAULT_CLIP = Path("media/synthetic_1080p25.mp4")
DEFAULT_SUB = Path("media/synthetic_360p25.mp4")


def _clips(args) -> list[Path]:
    paths = [Path(p) for p in args.clip] if getattr(args, "clip", None) else [DEFAULT_CLIP]
    if paths == [DEFAULT_CLIP] and not DEFAULT_CLIP.exists():
        logging.info("no clip given, generating %s", DEFAULT_CLIP)
        clips.synthetic(DEFAULT_CLIP)
    return paths


def _sub_clips(args) -> list[Path]:
    paths = [Path(p) for p in args.sub_clip] if getattr(args, "sub_clip", None) else [DEFAULT_SUB]
    if paths == [DEFAULT_SUB] and not DEFAULT_SUB.exists():
        logging.info("generating substream clip %s", DEFAULT_SUB)
        clips.synthetic(DEFAULT_SUB, size=clips.SUB[0], bitrate=clips.SUB[1])
    return paths


def _building(args, n: int) -> Building:
    return Building(_clips(args), n, sub_clips=_sub_clips(args))


def _size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def _pipeline_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("ingest")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8554, help="8554 = recorder direct, 9554 = through the relay")
    g.add_argument("--stream", choices=("main", "sub"), default="main", help="main = 1080p, sub = 640x360 substream")
    g.add_argument("--arch", choices=("threads", "procs", "cuda"), default="threads")
    g.add_argument("--procs", type=int, default=4, help="decoder processes (arch=procs)")
    g.add_argument("--slots-per-proc", type=int, default=32)
    g.add_argument("--hwaccel", help="hardware decode for threads/procs: videotoolbox (Mac), cuda (NVIDIA)")
    g.add_argument("--decode-threads", type=int, default=0, help="per stream; 0 = ffmpeg default (one per core)")
    g.add_argument("--size", type=_size, default=(640, 360), help="detector input WxH")
    g.add_argument("--interpolation", help="resize filter, e.g. FAST_BILINEAR")
    g.add_argument("--sample-fps", type=float, default=0.0, help="0 = every frame")
    g.add_argument("--keyframes-only", action="store_true")
    g = p.add_argument_group("inference")
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--batch", type=int, default=1)
    g.add_argument("--queue", type=int, default=64)
    g.add_argument("--drop", choices=("newest", "oldest"), default="newest")
    g.add_argument("--max-age", type=float, default=2.0, help="seconds since capture before a frame is shed")
    g.add_argument("--detector", choices=("null", "cost", "yolo", "trt"), default="cost")
    g.add_argument("--weights", default="yolo11n.pt", help="yolo weights, or a .engine for --detector trt")
    g.add_argument("--cost-base-ms", type=float, default=8.0)
    g.add_argument("--cost-per-image-ms", type=float, default=1.5)
    g = p.add_argument_group("run")
    g.add_argument("--duration", type=float, default=30.0, help="seconds after warm-up; 0 = until Ctrl-C")
    g.add_argument("--warmup", type=float, default=5.0)


def _config(args, urls: dict[str, str]) -> Config:
    reader = ReaderOptions(
        size=args.size, sample_fps=args.sample_fps, keyframes_only=args.keyframes_only,
        decode_threads=args.decode_threads, hwaccel=args.hwaccel, interpolation=args.interpolation,
    )
    return Config(
        urls=urls, arch=args.arch, procs=args.procs, slots_per_proc=args.slots_per_proc,
        workers=args.workers, batch=args.batch, queue_size=args.queue, drop=args.drop,
        max_age_s=args.max_age, detector=args.detector, weights=args.weights,
        cost_base_ms=args.cost_base_ms, cost_per_image_ms=args.cost_per_image_ms, reader=reader,
    )


# --- video pipeline ------------------------------------------------------------------


def cmd_clip(args) -> None:
    out = Path(args.out)
    size, rate = (clips.SUB if args.sub else clips.MAIN)
    if args.src:
        clips.from_video(Path(args.src), out, seconds=args.seconds, size=size, bitrate=rate)
    else:
        clips.synthetic(out, seconds=args.seconds or 30, size=size, bitrate=rate)
    print(out)


def cmd_building(args) -> None:
    with _building(args, args.cams) as b:
        for cam, url in [*b.urls().items(), *b.urls(stream="sub").items()]:
            print(cam, url)
        signal.sigwait({signal.SIGINT, signal.SIGTERM})


def cmd_relay(args) -> None:
    relay = Relay(args.listen, (args.upstream_host, args.upstream_port), load_schedule(args.schedule and Path(args.schedule)),
                  Path(args.events) if args.events else None)
    asyncio.run(relay.serve())


def cmd_run(args) -> None:
    sfx = "_sub" if args.stream == "sub" else ""
    urls = {Building.cam_name(i): f"rtsp://{args.host}:{args.port}/{Building.cam_name(i)}{sfx}" for i in range(args.cams)}
    out = Path(args.out) if args.out else Path(f"results/run-{args.cams}cams-{int(time.time())}.json")
    snap = run(_config(args, urls), args.duration, args.warmup, out=out, dashboard_port=args.dashboard,
               events=Path(args.events) if args.events else None)
    print(json.dumps(snap["totals"], indent=2))
    print(f"wrote {out}")


SWEEP_COLS = ("cams", "received_fps", "processed_fps", "processed_pct", "skipped", "dropped_queue",
              "dropped_stale", "lost_upstream", "max_lag_s", "p50_ms", "p99_ms", "cpu_pct_avg")


def cmd_sweep(args) -> None:
    counts = [int(c) for c in args.cams.split(",")]
    out_dir = Path(args.out or f"results/sweep-{int(time.time())}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in counts:
        logging.info("=== %d cameras ===", n)
        with _building(args, n) as b:
            urls = b.urls(port=args.port, stream=args.stream)
            snap = run(_config(args, urls), args.duration, args.warmup, report_every_s=args.duration, out=out_dir / f"{n:02d}cams.json")
        rows.append({"cams": n, **{k: snap["totals"].get(k) for k in SWEEP_COLS if k != "cams"}})
        time.sleep(1)

    with (out_dir / "sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SWEEP_COLS)
        w.writeheader()
        w.writerows(rows)
    print("  ".join(f"{c:>14}" for c in SWEEP_COLS))
    for r in rows:
        print("  ".join(f"{'-' if r[c] is None else r[c]:>14}" for c in SWEEP_COLS))
    print(f"wrote {out_dir}/sweep.csv")


def cmd_soak(args) -> None:
    from .soak import soak

    out_dir = Path(args.out or f"results/soak-{int(time.time())}")
    with _building(args, args.cams) as b:
        soak(b, lambda urls: _config(args, urls), args.hours, out_dir, seed=args.seed, mean_gap_s=args.mean_gap,
             stream_mbps=0.5 if args.stream == "sub" else 3.0, stream=args.stream, dashboard_port=args.dashboard,
             external_metrics=args.external_metrics)
    print((out_dir / "report.json").read_text())


def cmd_site_export(args) -> None:
    from .site import export_site, write_site
    from .world.layout import mall_atrium

    layout = mall_atrium()
    if args.from_render:
        video = Path(args.path_prefix) if args.path_prefix else Path(args.from_render).resolve()
        urls = {c.name: f"file://{video / (c.name + '.mp4')}" for c in layout.cameras}
    else:
        urls = {c.name: f"rtsp://{args.host}:{args.port}/{c.name}_sub" for c in layout.cameras}
    site = export_site(layout, urls)
    if args.from_render:
        from .sched.activity import calibrate_empty

        packets = json.loads((Path(args.from_render) / "packets.json").read_text())
        for cam in site["cameras"]:
            pk = packets[cam["id"]]
            cam["empty_bytes"] = round(calibrate_empty(pk["empty_sizes"], pk["empty_keys"]), 1)
    write_site(site, Path(args.out))
    print(args.out)


def cmd_audit(args) -> None:
    from .audit import audit_files

    print(json.dumps(audit_files(Path(args.live), Path(args.recount), args.quantile), indent=1))


def cmd_soak_report(args) -> None:
    from .soak import summarize

    report = summarize(Path(args.dir))
    (Path(args.dir) / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# --- analytics and planning ------------------------------------------------------------


def cmd_analytics(args) -> None:
    from .world.sensors import SensorParams
    from .world.simulate import SimConfig, simulate, write

    cfg = SimConfig(minutes=args.minutes, report_min=args.report_min, seed=args.seed, tick_hz=args.hz,
                    sensors=SensorParams(reid_noise=args.reid_noise))
    result = simulate(cfg)
    out_dir = Path(args.out or f"results/analytics-{int(time.time())}")
    write(result, out_dir)
    print(f"\n{result['visitors']} visitors, {result['detections']:,} detections, floor coverage {result['coverage']}")
    cols = ("footfall_error_pct", "footfall_window_mape_pct", "occupancy_mape_pct", "queue_len_mae",
            "queue_time_median_abs_err_s", "ids_per_visitor", "identity_purity")
    print(f"{'estimator':<12}" + "".join(f"{c:>28}" for c in cols))
    for name, s in result["scores"].items():
        print(f"{name:<12}" + "".join(f"{'-' if s.get(c) is None else s.get(c):>28}" for c in cols))
    tcols = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "MODA", "ID_switches")
    print("\nfloor-plane tracking (1 m match, scored where a camera can see):")
    print(f"{'estimator':<12}" + "".join(f"{c:>12}" for c in tcols))
    for name, m in result["tracking"].items():
        print(f"{name:<12}" + "".join(f"{m[c]:>12}" for c in tcols))
    print(f"wrote {out_dir}")


def cmd_schedule_eval(args) -> None:
    from .world.schedule_eval import ScenarioConfig, run as run_eval

    cfg = ScenarioConfig(name=args.name, minutes=args.minutes, warmup_min=args.warmup_min,
                         arrivals_per_min=args.arrivals, seed=args.seed, noise=args.noise)
    out = Path(args.out or f"results/schedule-{args.name}")
    r = run_eval(cfg, out)
    cols = ("decoded_pct", "inferred_pct", "inferences_per_s", "HOTA", "IDF1", "MOTA", "footfall_error_pct")
    print(f"\nscenario {args.name}: {args.arrivals}/min arrivals, {args.minutes} min, render {r['render_s']} s")
    print(f"{'policy':<10}" + "".join(f"{c:>20}" for c in cols))
    for name, v in r["policies"].items():
        print(f"{name:<10}" + "".join(f"{v[c]:>20}" for c in cols))
    print("activity detector:", r["activity_detector"])
    print(f"wrote {out}")


def cmd_budget(args) -> None:
    from dataclasses import fields

    from .budget import Site, budget, to_markdown

    site = Site(**{f.name: getattr(args, f.name) for f in fields(Site)})
    b = budget(site)
    print(json.dumps(b, indent=1) if args.json else to_markdown(b))


def main() -> None:
    ap = argparse.ArgumentParser(prog="turnstile", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("clip", help="make a CCTV-profile clip")
    p.add_argument("--src", help="real video to re-encode; omit for a synthetic pattern")
    p.add_argument("--sub", action="store_true", help="substream profile (640x360, 512 kbit/s)")
    p.add_argument("--seconds", type=int)
    p.add_argument("--out", default=str(DEFAULT_CLIP))
    p.set_defaults(fn=cmd_clip)

    p = sub.add_parser("building", help="run a simulated building")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--clip", action="append", help="repeatable; cameras cycle through clips")
    p.add_argument("--sub-clip", action="append", help="substream clips, same length and GOP as --clip")
    p.set_defaults(fn=cmd_building)

    p = sub.add_parser("relay", help="fault-injecting relay in front of the recorder")
    p.add_argument("--listen", type=int, default=9554)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=8554)
    p.add_argument("--schedule", help="JSON fault schedule")
    p.add_argument("--events", help="append fault events as JSON lines here")
    p.set_defaults(fn=cmd_relay)

    p = sub.add_parser("run", help="run the pipeline against a building")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--out")
    p.add_argument("--dashboard", type=int, metavar="PORT", help="serve the live ledger dashboard on this port")
    p.add_argument("--events", help="relay event log to overlay on the dashboard")
    _pipeline_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("sweep", help="pipeline across camera counts")
    p.add_argument("--cams", default="1,2,4,8,16")
    p.add_argument("--clip", action="append")
    p.add_argument("--sub-clip", action="append")
    p.add_argument("--out")
    _pipeline_args(p)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("soak", help="long run under random faults")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mean-gap", type=float, default=120.0, help="mean seconds between faults")
    p.add_argument("--dashboard", type=int, default=8088, metavar="PORT")
    p.add_argument("--external-metrics", metavar="URL",
                   help="don't start a pipeline; score one already reading from the relay via its /metrics (e.g. DeepStream)")
    p.add_argument("--clip", action="append")
    p.add_argument("--sub-clip", action="append")
    p.add_argument("--out")
    _pipeline_args(p)
    p.set_defaults(fn=cmd_soak)

    p = sub.add_parser("site-export", help="write the synthetic building as a site file for the DeepStream app")
    p.add_argument("--out", default="site/site.yaml")
    p.add_argument("--host", default="127.0.0.1", help="where the cameras (or the fault relay) are reachable")
    p.add_argument("--port", type=int, default=9554, help="9554 = through the fault relay, 8554 = recorder direct")
    p.add_argument("--from-render", help="use rendered clips (schedule-eval video dir) as file:// sources, with calibration")
    p.add_argument("--path-prefix", help="where the rendered clips are mounted inside the container, e.g. /media/world")
    p.set_defaults(fn=cmd_site_export)

    p = sub.add_parser("audit", help="error bands for live reports from a full-rate recount of the same recordings")
    p.add_argument("--live", required=True, help="live reports (JSON lines)")
    p.add_argument("--recount", required=True, help="reports from re-running the recordings with --policy all")
    p.add_argument("--quantile", type=float, default=90.0)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("soak-report", help="summarise a soak directory")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_soak_report)

    p = sub.add_parser("analytics", help="score footfall/queue/identity against synthetic ground truth")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--report-min", type=float, default=15.0)
    p.add_argument("--hz", type=float, default=5.0, help="analytics frames per second per camera")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reid-noise", type=float, default=0.18, help="appearance embedding noise; higher = weaker ReID model")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_analytics)

    p = sub.add_parser("schedule-eval", help="compute-follows-people: scheduling policies vs accuracy on rendered video")
    p.add_argument("--name", default="busy")
    p.add_argument("--minutes", type=float, default=6.0)
    p.add_argument("--warmup-min", type=float, default=4.0)
    p.add_argument("--arrivals", type=float, default=15.0, help="visitors per minute")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--noise", type=float, default=3.0, help="sensor noise (8-bit levels)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_schedule_eval)

    from dataclasses import fields

    from .budget import Site

    p = sub.add_parser("budget", help="bandwidth, storage and cost for a site")
    for f in fields(Site):
        p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=type(f.default), default=f.default)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_budget)

    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    args.fn(args)


if __name__ == "__main__":
    main()
