"""Camera readers: RTSP -> decode -> resize -> sink.

A reader knows nothing about where frames go. The sink decides: an in-process queue
(baseline), a shared-memory slot (multi-process), or a GPU tensor (later). Each reader
times its stages so a run can say where the time went:

    wait     blocked in demux: network or an idle camera, not work
    decode   compressed packet -> raw frame (CPU, VideoToolbox, or NVDEC)
    convert  colour conversion + resize to the detector size
    handoff  writing into the sink
"""

from __future__ import annotations

import contextlib
import logging
import queue
import random
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import av
import numpy as np

from .ledger import Ledger

log = logging.getLogger("turnstile.ingest")


@dataclass(slots=True)
class Frame:
    cam: str
    pts_s: float | None
    t_decoded: float
    t_captured: float  # estimated, from pts and the camera's live edge
    image: np.ndarray


class Sink(Protocol):
    def __call__(
        self, cam: str, pts_s: float | None, t_decoded: float, t_captured: float, image: np.ndarray
    ) -> None: ...


@dataclass
class ReaderOptions:
    size: tuple[int, int] = (640, 360)
    sample_fps: float = 0.0
    keyframes_only: bool = False
    decode_threads: int = 0
    hwaccel: str | None = None  # "videotoolbox", "cuda", ...
    interpolation: str | None = None  # swscale filter for resize, e.g. "FAST_BILINEAR"
    max_decode_errors: int = 50  # consecutive bad packets before the stream is treated as dead
    open_timeout_s: float = 5.0
    read_timeout_s: float = 5.0
    # reconnect: a few quick retries (most link blips are short), then exponential backoff
    fast_retries: int = 4
    fast_retry_s: float = 0.25
    max_backoff_s: float = 4.0


def open_options(opts: ReaderOptions) -> dict[str, str]:
    """RTSP over TCP, with the stall timeout enforced by FFmpeg's own socket timeout (microseconds).

    Not PyAV's `timeout=`: PyAV enforces that in an interrupt callback that takes the GIL every time
    FFmpeg calls it, which is on every socket read. N camera threads waiting for packets then keep
    the GIL from everything else: profiled at 16 streams, readers held it in 89% of GIL samples and
    the batching detector, which needs it to drive the GPU, ran a batch in 407 ms instead of 35 ms.

    FFmpeg's RTSP/TCP demuxer gives up on a frozen link only at its second socket timeout (measured:
    timeout=5 s raised 10.2 s after the last packet), so it gets half the read timeout to keep the
    stall detected in `read_timeout_s`.
    """
    us = int(max(opts.open_timeout_s, opts.read_timeout_s) / 2 * 1e6)
    return {"rtsp_transport": "tcp", "timeout": str(us)}


class Backoff:
    """Quick retries first, then exponential with jitter so 30 cameras don't reconnect in lockstep."""

    def __init__(self, fast_retries: int, fast_s: float, max_s: float):
        self.fast_retries, self.fast_s, self.max_s = fast_retries, fast_s, max_s
        self.attempt = 0

    def next(self) -> float:
        self.attempt += 1
        if self.attempt <= self.fast_retries:
            return self.fast_s
        base = min(self.max_s, self.fast_s * 2 ** (self.attempt - self.fast_retries))
        return base * random.uniform(0.75, 1.25)

    def reset(self) -> None:
        self.attempt = 0


class QueueSink:
    """Bounded in-process queue with a drop policy. Used by the baseline."""

    def __init__(self, q: queue.Queue, ledger: Ledger, drop: str = "newest"):
        self.q, self.ledger, self.drop = q, ledger, drop

    def __call__(self, cam, pts_s, t_decoded, t_captured, image) -> None:
        item = Frame(cam, pts_s, t_decoded, t_captured, image)
        try:
            self.q.put_nowait(item)
            return
        except queue.Full:
            pass
        if self.drop == "newest":
            self.ledger.mark(cam, "dropped_queue")
            return
        # drop-oldest: evict the stalest queued frame to make room for this one
        with contextlib.suppress(queue.Empty):
            self.ledger.mark(self.q.get_nowait().cam, "dropped_queue")
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.ledger.mark(cam, "dropped_queue")


class CameraReader(threading.Thread):
    STAGES = ("wait", "decode", "convert", "handoff")

    def __init__(self, cam: str, url: str, sink: Sink, ledger: Ledger, stop: threading.Event, opts: ReaderOptions):
        super().__init__(name=f"reader-{cam}", daemon=True)
        self.cam, self.url, self.sink, self.ledger, self.stop, self.opts = cam, url, sink, ledger, stop, opts
        self.sample_period = 1.0 / opts.sample_fps if opts.sample_fps > 0 else 0.0
        self._decoded_once = False
        w, h = opts.size
        self._reformat = {"width": w, "height": h, "format": "rgb24"}
        if opts.interpolation:
            self._reformat["interpolation"] = opts.interpolation

    def _convert(self, frame):
        """Decoded frame -> what the sink gets. CPU: RGB ndarray at the detector size."""
        return frame.to_ndarray(**self._reformat)

    def _open(self):
        kw: dict = {"options": open_options(self.opts)}
        if self.opts.hwaccel:
            from av.codec.hwaccel import HWAccel

            kw["hwaccel"] = HWAccel(device_type=self.opts.hwaccel, allow_software_fallback=False)
        return av.open(self.url, **kw)

    def run(self) -> None:
        backoff = Backoff(self.opts.fast_retries, self.opts.fast_retry_s, self.opts.max_backoff_s)
        down_since: float | None = None
        seen = False  # outages only count once a camera has been seen; before that we can't know it exists
        while not self.stop.is_set():
            try:
                container = self._open()
            except Exception as e:
                down_since = down_since or time.monotonic()
                wait = backoff.next()
                log.warning("%s: open failed (%s), retry in %.2fs", self.cam, e, wait)
                self.stop.wait(wait)
                continue

            if down_since is not None and seen:
                self.ledger.outage(self.cam, time.monotonic() - down_since)
            down_since = None
            seen = True
            backoff.reset()
            try:
                self._consume(container, rejoin=self._decoded_once)
            except Exception as e:
                log.warning("%s: stream error (%s)", self.cam, e)
            finally:
                container.close()
            if not self.stop.is_set():
                down_since = time.monotonic()

    def _consume(self, container, rejoin: bool = False) -> None:
        """Decode until the stream ends or errors.

        `rejoin`: this is a reconnect. Frames before the first keyframe are then lost to the outage
        and charged as such; on the very first connection they predate the session and are not counted.
        """
        stream = container.streams.video[0]
        cc = stream.codec_context
        cc.thread_type = "AUTO"
        if self.opts.decode_threads:
            cc.thread_count = self.opts.decode_threads
        if self.opts.keyframes_only:
            cc.skip_frame = "NONKEY"
        tb = stream.time_base
        next_sample = None
        st = dict.fromkeys(self.STAGES, 0.0)
        n_frames = 0
        pc = time.perf_counter
        t_prev = pc()
        synced = False  # joined mid-GOP: nothing decodes until the first keyframe
        errors = 0

        for packet in container.demux(stream):
            t_pkt = pc()
            st["wait"] += t_pkt - t_prev
            if self.stop.is_set():
                return
            if not synced:
                if not packet.is_keyframe:
                    # undecodable until the next keyframe
                    if packet.size and rejoin:
                        self.ledger.mark(self.cam, "lost_upstream")
                    t_prev = pc()
                    continue
                synced = True
                self._decoded_once = True
            try:
                frames = packet.decode()
                errors = 0
            except av.error.FFmpegError as e:
                # a corrupt packet costs frames (they show up as a PTS gap), not the connection
                errors += 1
                if errors >= self.opts.max_decode_errors:
                    raise RuntimeError(f"{errors} consecutive decode errors, last: {e}") from e
                t_prev = pc()
                continue
            t_dec = pc()
            st["decode"] += t_dec - t_pkt

            for frame in frames:
                now = time.monotonic()
                pts_s = float(frame.pts * tb) if frame.pts is not None else None
                t_captured = self.ledger.received(self.cam, pts_s, now, gaps_are_skips=self.opts.keyframes_only)
                n_frames += 1

                if self.sample_period and pts_s is not None:
                    if next_sample is not None and pts_s < next_sample:
                        self.ledger.mark(self.cam, "skipped")
                        continue
                    next_sample = pts_s + self.sample_period

                t0 = pc()
                image = self._convert(frame)
                t1 = pc()
                self.sink(self.cam, pts_s, now, t_captured, image)
                st["convert"] += t1 - t0
                st["handoff"] += pc() - t1

            if n_frames >= 25:
                self.ledger.add_stages(self.cam, st, n_frames)
                st = dict.fromkeys(self.STAGES, 0.0)
                n_frames = 0
            t_prev = pc()


def start_readers(
    urls: dict[str, str], sink: Sink, ledger: Ledger, stop: threading.Event, opts: ReaderOptions
) -> list[CameraReader]:
    readers = [CameraReader(cam, url, sink, ledger, stop, opts) for cam, url in urls.items()]
    for r in readers:
        r.start()
    return readers
