"""Arguments and helpers shared by several commands."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..pipeline.ingest import ReaderOptions
from ..pipeline.run import Config
from ..sim import clips
from ..sim.building import Building

log = logging.getLogger(__name__)

DEFAULT_CLIP = Path("media/synthetic_1080p25.mp4")
DEFAULT_SUB_CLIP = Path("media/synthetic_360p25.mp4")


def parse_size(text: str) -> tuple[int, int]:
    """'640x360' -> (640, 360)."""
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}") from e


def add_clip_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--clip", action="append", help="main-stream clip; repeatable, cameras cycle through clips")
    p.add_argument("--sub-clip", action="append", help="substream clip; same length and GOP as --clip")


def main_clips(args: argparse.Namespace) -> list[Path]:
    paths = [Path(p) for p in args.clip] if getattr(args, "clip", None) else [DEFAULT_CLIP]
    if paths == [DEFAULT_CLIP] and not DEFAULT_CLIP.exists():
        log.info("generating %s", DEFAULT_CLIP)
        clips.synthetic(DEFAULT_CLIP)
    return paths


def sub_clips(args: argparse.Namespace) -> list[Path]:
    paths = [Path(p) for p in args.sub_clip] if getattr(args, "sub_clip", None) else [DEFAULT_SUB_CLIP]
    if paths == [DEFAULT_SUB_CLIP] and not DEFAULT_SUB_CLIP.exists():
        log.info("generating %s", DEFAULT_SUB_CLIP)
        clips.synthetic(DEFAULT_SUB_CLIP, size=clips.SUB[0], bitrate=clips.SUB[1])
    return paths


def building(args: argparse.Namespace, cams: int) -> Building:
    return Building(main_clips(args), cams, sub_clips=sub_clips(args))


def add_pipeline_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("ingest")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8554, help="8554 = recorder direct, 9554 = through the fault relay")
    g.add_argument("--stream", choices=("main", "sub"), default="main", help="main = 1080p, sub = 640x360")
    g.add_argument("--arch", choices=("naive", "threads", "procs", "cuda"), default="threads")
    g.add_argument("--procs", type=int, default=4, help="decoder processes (--arch procs)")
    g.add_argument("--slots-per-proc", type=int, default=32)
    g.add_argument("--hwaccel", help="hardware decode: videotoolbox (macOS), cuda (NVIDIA)")
    g.add_argument("--decode-threads", type=int, default=0, help="per stream; 0 = ffmpeg default (one per core)")
    g.add_argument("--size", type=parse_size, default=(640, 360), help="detector input WxH")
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
    g.add_argument("--weights", default="yolo11n.pt", help="YOLO weights, or a .engine for --detector trt")
    g.add_argument("--cost-base-ms", type=float, default=8.0)
    g.add_argument("--cost-per-image-ms", type=float, default=1.5)
    g = p.add_argument_group("run")
    g.add_argument("--duration", type=float, default=30.0, help="seconds after warm-up; 0 = until interrupted")
    g.add_argument("--warmup", type=float, default=5.0)


def pipeline_config(args: argparse.Namespace, urls: dict[str, str]) -> Config:
    reader = ReaderOptions(
        size=args.size,
        sample_fps=args.sample_fps,
        keyframes_only=args.keyframes_only,
        decode_threads=args.decode_threads,
        hwaccel=args.hwaccel,
        interpolation=args.interpolation,
    )
    return Config(
        urls=urls,
        arch=args.arch,
        procs=args.procs,
        slots_per_proc=args.slots_per_proc,
        workers=args.workers,
        batch=args.batch,
        queue_size=args.queue,
        drop=args.drop,
        max_age_s=args.max_age,
        detector=args.detector,
        weights=args.weights,
        cost_base_ms=args.cost_base_ms,
        cost_per_image_ms=args.cost_per_image_ms,
        reader=reader,
    )


def print_table(rows: list[dict], cols: tuple[str, ...], key: str, width: int = 14) -> None:
    print(f"{key:<16}" + "".join(f"{c:>{width}}" for c in cols))
    for row in rows:
        print(f"{row[key]!s:<16}" + "".join(f"{'-' if row.get(c) is None else row.get(c)!s:>{width}}" for c in cols))
