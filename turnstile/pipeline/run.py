"""Pipeline runner: ingest (threads or processes) -> batching workers -> detector, all through one ledger.

arch=naive    per-camera threads that decode and run the detector inline, batch 1 (what people write first)
arch=threads  per-camera reader threads, one in-process queue (the baseline)
arch=procs    decoder processes writing into shared memory (see multiproc.py)
arch=cuda     NVDEC decode, frames stay on the GPU (see gpu/cuda_ingest.py; NVIDIA only)
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import psutil

from . import detect
from .gpustats import GpuSampler
from .ingest import QueueSink, ReaderOptions, start_readers
from .ledger import Ledger, format_table

if TYPE_CHECKING:
    from .multiproc import DecoderPool

log = logging.getLogger("turnstile.run")


@dataclass
class Config:
    urls: dict[str, str]
    arch: str = "threads"
    fps: float = 25.0
    procs: int = 4
    slots_per_proc: int = 32
    workers: int = 2
    batch: int = 1
    batch_wait_ms: float = 5.0
    queue_size: int = 64
    drop: str = "newest"
    max_age_s: float = 2.0
    detector: str = "cost"
    cost_base_ms: float = 8.0
    cost_per_image_ms: float = 1.5
    weights: str = "yolo11n.pt"
    reader: ReaderOptions = field(default_factory=ReaderOptions)


FrameItem = tuple[int | None, str, float, Any]  # (shared-memory slot or None, camera, capture time, image)


class FrameSource(Protocol):
    """Where workers take frames from: an in-process queue, a shared-memory pool, or GPU memory."""

    def get(self, timeout: float) -> FrameItem: ...
    def release(self, slot: int | None) -> None: ...
    def qsize(self) -> int: ...


class QueueSource:
    """Adapter so threaded ingest looks like the shared-memory pool to workers."""

    def __init__(self, q: queue.Queue):
        self.q = q

    def get(self, timeout: float) -> FrameItem:
        f = self.q.get(timeout=timeout)
        return None, f.cam, f.t_captured, f.image

    def release(self, slot: int | None) -> None:
        pass

    def qsize(self) -> int:
        return self.q.qsize()


class Worker(threading.Thread):
    def __init__(
        self, idx: int, source: FrameSource, det: detect.Detector, ledger: Ledger, cfg: Config, stop: threading.Event
    ):
        super().__init__(name=f"worker-{idx}", daemon=True)
        self.source, self.det, self.ledger, self.cfg, self.stop = source, det, ledger, cfg, stop

    def run(self) -> None:
        wait = self.cfg.batch_wait_ms / 1000
        pc = time.perf_counter
        while not self.stop.is_set():
            try:
                first = self.source.get(timeout=0.1)
            except queue.Empty:
                continue
            t_gather = pc()
            batch = [first]
            deadline = time.monotonic() + wait
            while len(batch) < self.cfg.batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.source.get(timeout=remaining))
                except queue.Empty:
                    break
            t_infer = pc()

            now = time.monotonic()
            fresh = []
            for slot, cam, t_cap, image in batch:
                if now - t_cap > self.cfg.max_age_s:
                    self.ledger.mark(cam, "dropped_stale")
                    self.source.release(slot)
                else:
                    fresh.append((slot, cam, t_cap, image))
            if not fresh:
                continue
            self.det([img for _, _, _, img in fresh])
            t_done = pc()
            done = time.monotonic()
            for slot, *_ in fresh:
                self.source.release(slot)
            self.ledger.processed_batch(
                [(cam, done - t_cap) for _, cam, t_cap, _ in fresh],
                {"gather": t_infer - t_gather, "infer": t_done - t_infer},
            )


class Pipeline:
    """Start/stop handle so long runs (soak, dashboard) can poll the ledger while it runs."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ledger = Ledger(cfg.fps)
        self.stop = threading.Event()
        self.pool: DecoderPool | None = None
        self.source: FrameSource
        # the detector is loaded and warmed before any camera starts: done lazily on the first frame, model
        # load and imports compete for the GIL with every reader thread and can take longer than the run
        if cfg.arch == "cuda":
            from ..gpu.cuda_ingest import share_primary_context

            share_primary_context()  # before the detector warms up: NVDEC needs the context's flags
        det = self._make_detector() if cfg.arch != "naive" else None
        if cfg.arch == "naive":
            from .naive import NoQueue, start_naive_readers

            start_naive_readers(cfg.urls, self._make_detector, self.ledger, self.stop, cfg.reader)
            self.naive_source = NoQueue()
            self.workers: list[Worker] = []
            return
        if cfg.arch == "threads":
            q: queue.Queue = queue.Queue(maxsize=cfg.queue_size)
            start_readers(cfg.urls, QueueSink(q, self.ledger, cfg.drop), self.ledger, self.stop, cfg.reader)
            self.source = QueueSource(q)
        elif cfg.arch == "procs":
            from .multiproc import DecoderPool

            self.pool = DecoderPool(cfg.urls, cfg.procs, cfg.slots_per_proc, cfg.reader, cfg.fps, self.ledger)
            self.source = self.pool
        elif cfg.arch == "cuda":
            from ..gpu.cuda_ingest import GpuQueue, start_cuda_readers

            gq = GpuQueue(self.ledger, cfg.queue_size)
            start_cuda_readers(cfg.urls, gq, self.ledger, self.stop, cfg.reader)
            self.source = gq
        else:
            raise ValueError(f"unknown arch {cfg.arch!r}")
        assert det is not None
        self.workers = [Worker(i, self.source, det, self.ledger, cfg, self.stop) for i in range(cfg.workers)]
        for w in self.workers:
            w.start()

    def _make_detector(self) -> detect.Detector:
        """A loaded and warmed detector: one call on a blank batch of the run's shape."""
        cfg = self.cfg
        w, h = cfg.reader.size
        det: detect.Detector
        if cfg.detector == "trt":
            import torch

            from ..gpu.cuda_ingest import TrtDetector

            det = TrtDetector(cfg.weights, imgsz=(h, w))
            blank: Any = torch.zeros(3, h, w, device="cuda")
        else:
            import numpy as np

            det = detect.build(
                cfg.detector,
                cost_base_ms=cfg.cost_base_ms,
                cost_per_image_ms=cfg.cost_per_image_ms,
                weights=cfg.weights,
            )
            blank = np.zeros((h, w, 3), np.uint8)
        det([blank] * max(1, cfg.batch if cfg.arch != "naive" else 1))
        return det

    def queue_depth(self) -> int:
        return self.naive_source.qsize() if self.cfg.arch == "naive" else self.source.qsize()

    def close(self) -> None:
        self.stop.set()
        if self.pool:
            self.pool.close()


def config_dict(cfg: Config) -> dict:
    d = asdict(cfg)
    d.pop("urls")
    d["cams"] = len(cfg.urls)
    return d


def run(
    cfg: Config,
    duration_s: float,
    warmup_s: float = 5.0,
    report_every_s: float = 5.0,
    out: Path | None = None,
    dashboard_port: int | None = None,
    events: Path | None = None,
) -> dict:
    """Run for `duration_s` after warm-up (0 = until Ctrl-C) and return the final ledger snapshot."""
    pipe = Pipeline(cfg)
    if dashboard_port:
        from .monitor import Monitor

        Monitor(pipe, dashboard_port, events)
    if duration_s <= 0:
        duration_s = float("inf")
    # this process + decoder processes only (the simulated building is also our child; exclude it)
    tracked = [psutil.Process()] + [psutil.Process(p.pid) for p in (pipe.pool.procs if pipe.pool else [])]

    def cpu_all() -> float:
        total = 0.0
        for p in tracked:
            with contextlib.suppress(psutil.Error):
                total += p.cpu_percent(None)
        return total

    gpu = GpuSampler.start_default()
    pipe.stop.wait(warmup_s)
    pipe.ledger.reset()
    gpu.reset()
    cpu_all()
    cpu_samples: list[float] = []
    end = time.monotonic() + duration_s
    try:
        while time.monotonic() < end:
            pipe.stop.wait(min(report_every_s, max(0.0, end - time.monotonic())))
            cpu_samples.append(cpu_all())
            log.info(
                "\n%s\ncpu %.0f%% (%d cores), queue %d",
                format_table(pipe.ledger.snapshot()),
                cpu_samples[-1],
                psutil.cpu_count(),
                pipe.queue_depth(),
            )
    except KeyboardInterrupt:
        pass
    finally:
        snap = pipe.ledger.snapshot()
        gpu.stop()
        pipe.close()

    snap["totals"]["cpu_pct_avg"] = round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else None
    snap["totals"].update(gpu.summary())
    snap["config"] = config_dict(cfg)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(snap, indent=2))
    return snap
