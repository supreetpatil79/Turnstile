"""Everything the DeepStream probes decide, with no GStreamer in sight (so it is unit-tested on any machine).

SourceState    one camera: frame accounting (the ledger) + the bitstream activity scheduler
LatencyMeter   mux-to-analytics latency, safe against wall-clock steps
FloorProjector bbox foot point -> floor metres, per camera
TrackHub       per-camera tracker outputs -> cross-camera fusion -> door counts, queue, reports
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np

from turnstile.analytics.counting import DoorCounter, ZoneDwell
from turnstile.analytics.fusion import Fusion
from turnstile.analytics.tracker import LocalTrack
from turnstile.sched.activity import CameraScheduler
from turnstile.world.layout import Door

NS = 1_000_000_000


def process_threads(status: Path = Path("/proc/self/status")) -> int:
    """OS threads in this process, GStreamer's included (threading.active_count() sees only Python's).

    prometheus_client's process collector exports memory and file handles but not threads, and the
    soak's leak check needs all three.
    """
    try:
        for line in status.read_text().splitlines():
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except OSError:
        pass
    return threading.active_count()


PARSERS = ("h264parse", "h265parse")
DEPAYLOADERS = ("rtph264depay", "rtph265depay")


def compressed_origin(factory: str, parent_factory: str, is_rtsp: bool) -> str | None:
    """Which element inside nvurisrcbin should report compressed frames ("parser", "depay" or None).

    For RTSP, nvurisrcbin (DeepStream 7.1) builds rtph264depay -> h264parse -> tee -> decodebin, and the
    decodebin adds a second h264parse of its own. Counting both doubles every frame, and because the second
    one runs behind a queue its PTS interleave with the first's, which the gap check reads as lost frames.
    So for RTSP only the parser outside the decodebin counts; file sources have only the decodebin's.
    """
    if factory in PARSERS:
        if is_rtsp and parent_factory == "decodebin":
            return None
        return "parser"
    if factory in DEPAYLOADERS:
        return "depay"
    return None


def mux_is_live(urls: list[str]) -> bool:
    """nvstreammux's live-source: on for cameras, off when every source is a file.

    live-source tells the muxer its inputs are live feeds; replayed files are not. It does not pace them:
    `--realtime` does that per source before the muxer (floorsense_ds.build).
    """
    return not all(u.startswith("file://") for u in urls)


def rtsp_source_props(drop_on_latency: bool = False) -> dict:
    """nvurisrcbin properties for an RTSP camera.

    drop-on-latency is on by default in nvurisrcbin: a jitter buffer holding more than `latency` drops its
    oldest packets. Any pipeline-wide stall longer than that then loses frames on every camera at once.
    One camera reconnecting (a new RTSP session and NVDEC decoder) caused such stalls: in two 1-hour
    soaks, the 29 other cameras each lost up to 10 frames when a rebooted camera came back. Off, a stall
    shows up as latency (the soak's p99), not loss.
    """
    return {
        # seconds without data before nvurisrcbin reconnects: must exceed the GOP (first data after a
        # reconnect waits for a keyframe) and the start-up of all sessions, or a camera can loop on
        # reconnects; 2 s left one of 30 cameras resetting forever
        "rtsp-reconnect-interval": 10,
        "rtsp-reconnect-attempts": -1,
        "latency": 200,
        "drop-on-latency": drop_on_latency,
        "select-rtp-protocol": 4,  # TCP
    }


# nvurisrcbin (DeepStream 7.1) posts this as a bus WARNING from the bin each time its RTSP watchdog resets the
# source: "No data from source since last %u sec. Trying reconnection". It is the only reconnect signal.
RECONNECT_WARNING = "Trying reconnection"


def reconnecting_camera(src_name: str, text: str) -> str | None:
    """The camera id behind a bus warning if it reports a reconnect of one of our sources ("src-<cam>")."""
    if src_name.startswith("src-") and RECONNECT_WARNING in text:
        return src_name.removeprefix("src-")
    return None


@dataclass
class SourceState:
    """Frames are seen twice: compressed (after the parser) and decoded (after NVDEC).

    Compressed: count received, detect PTS gaps (lost upstream), ask the scheduler whether this
    frame should reach the detector. Decoded: pass or drop. A dropped frame never enters the
    batch, so inference and tracking cost scale with the frames the scheduler lets through.
    """

    cam: str
    fps: float
    # "all" = standard pipeline (every `stride`-th frame); "activity" = compute follows people: keyframes while
    # the bitstream is quiet, every `stride`-th frame while it shows motion or the tracker holds someone in view
    policy: str = "activity"
    stride: int = 5
    empty_bytes: float | None = None
    counts: Counter = field(default_factory=Counter)
    _pending: OrderedDict = field(default_factory=OrderedDict)
    _last_pts: int | None = None
    _origin: str | None = None
    _last_idx: int | None = None  # newest frame number seen (PTS x fps)
    _missing: OrderedDict = field(default_factory=OrderedDict)  # holes not yet LATE_S old
    _early: deque = field(default_factory=deque)  # newest frame number when a frame came with a taken number
    trace: PacketLog | None = None  # --packet-log: every buffer the probes see
    # how long a hole may wait for its frame before it counts as lost. On a congested link frames arrive
    # seconds late and stamped by arrival; replaying three traced 60 s throttles (scripts/ledger_check.py),
    # 10 s gave 476, 459, 460 lost against 529, 471, 381 short of an untouched camera (2 s: 629, 611, 611)
    LATE_S: ClassVar[float] = 10.0

    def __post_init__(self):
        self.scheduler = CameraScheduler(self.fps, self.policy, self.stride, empty_bytes=self.empty_bytes)
        self.lock = threading.Lock()

    @property
    def active(self) -> bool:
        if self.policy != "activity":
            return True
        return bool(self.scheduler.detector.active or self.scheduler.hold)

    def on_compressed(self, pts_ns: int | None, size: int, is_key: bool, origin: str = "parser") -> None:
        """One compressed frame. pts_ns None: the parser gave it no timestamp, which happens when packets
        arrive late (a throttled or slow link); it is still a frame received, not a frame lost."""
        with self.lock:
            # the parser is the reference point; a depayloader only counts until a parser shows up
            if self._origin == "parser" and origin != "parser":
                return
            if origin == "parser" and self._origin == "depay" and pts_ns is not None and pts_ns == self._last_pts:
                self._origin = "parser"  # the parser just took over: this frame was counted at the depayloader
                return
            self._origin = origin if self._origin != "parser" else self._origin
            self.counts["received"] += 1
            self._account(pts_ns)
            d = self.scheduler.on_packet(size, is_key)
            self.counts["decoded_planned"] += d.decode
            if pts_ns is None:
                return  # NVDEC will give it a timestamp of its own; on_decoded fails open for it
            self._last_pts = pts_ns
            self._pending[pts_ns] = d.infer
            while len(self._pending) > 512:
                self._pending.popitem(last=False)

    def _account(self, pts_ns: int | None) -> None:
        """Loss by frame number: a hole in the numbering is lost only if it is still empty LATE_S behind the
        newest frame, so a late frame that fills it is not counted as lost (the counter never goes down).
        A frame without a timestamp is a late one: it fills the oldest hole, or else takes the next number
        (measured: numbering them all after the newest left their own holes open and overcounted loss).
        A frame stamped early takes a number already seen, and the hole it leaves opens only when the next
        frame arrives: it is kept for LATE_S and fills that hole (measured: an untouched camera, every frame
        received, counted 13 lost in 10 minutes)."""
        if pts_ns is None:
            if self._missing:
                self._missing.popitem(last=False)
                return
            if self._last_idx is None:
                return
            idx = self._last_idx + 1
        else:
            idx = round(pts_ns * self.fps / NS)
        if self._last_idx is None:
            self._last_idx = idx
            return
        late = round(self.LATE_S * self.fps)
        if idx > self._last_idx:
            gap = idx - self._last_idx - 1
            if 0 < gap < self.fps * 3600:
                first_kept = max(self._last_idx + 1, idx - late)  # older holes are already past the horizon
                self.counts["lost_upstream"] += first_kept - (self._last_idx + 1)
                for k in range(first_kept, idx):
                    if self._early:
                        self._early.popleft()  # the early frame that left this hole
                    else:
                        self._missing[k] = None
            self._last_idx = idx
        elif idx in self._missing:
            del self._missing[idx]
        elif self._missing:
            # a frame whose number is taken is still a frame: on a congested link the jitter buffer stamps
            # bursts by arrival, so numbers repeat (measured: 1574, 1574, 1575, 1575, 1575) while holes stay open
            self._missing.popitem(last=False)
        else:
            self._early.append(self._last_idx)
        while self._missing and next(iter(self._missing)) <= self._last_idx - late:
            self._missing.popitem(last=False)
            self.counts["lost_upstream"] += 1
        while self._early and self._early[0] <= self._last_idx - late:
            self._early.popleft()  # a duplicate after all, or its hole was filled

    def on_decoded(self, pts_ns: int) -> bool:
        """True: let the frame through to the detector. False: drop it (skipped on purpose)."""
        with self.lock:
            infer = self._pending.pop(pts_ns, True)  # unknown frame: fail open
            if not infer:
                self.counts["skipped"] += 1
            return infer

    def on_processed(self, tracking: bool = False) -> None:
        """A frame came out of the tracker. tracking: someone is tracked in it, which keeps the camera awake:
        people standing still barely change the bitstream, and motion alone would let their camera sleep."""
        with self.lock:
            self.counts["processed"] += 1
            self.scheduler.hold = tracking

    def on_reconnect(self) -> None:
        with self.lock:
            self.counts["reconnects"] += 1
            self.counts["lost_upstream"] += len(self._missing)  # holes from before the outage never filled
            self._missing.clear()
            self._early.clear()
            self._last_pts = None
            self._last_idx = None


class PacketLog:
    """Every buffer at the ledger's probes, one JSON line each: the counting parser's output ("parser" or
    "depay"), NVDEC's ("decoded"), and with --box-log the tracker's. A PTS of -1 is a buffer without one.
    For checking the ledger against what really flowed; not for production runs."""

    def __init__(self, path: Path):
        self.f = path.open("a", buffering=1)
        self.lock = threading.Lock()

    def write(self, cam: str, stage: str, pts_ns: int, size: int | None = None, key: bool | None = None) -> None:
        rec: dict = {"cam": cam, "stage": stage, "pts": pts_ns, "t": round(time.time(), 4)}
        if size is not None:
            rec["size"] = size
        if key is not None:
            rec["key"] = key
        line = json.dumps(rec) + "\n"
        with self.lock:
            self.f.write(line)

    def close(self) -> None:
        self.f.close()


class LatencyMeter:
    """Mux-to-analytics latency: nvstreammux stamps each frame with the wall clock as it enters the muxer
    (`ntp_timestamp`, attach-sys-ts), and the analytics probe reads the wall clock again.

    A step in the wall clock between the two reads would count as latency. On 5 December the host's time
    service stepped the clock 9.4 s forward (it had resumed from hibernation that far behind), the VM's clock
    followed, and a soak recorded a p99 of 9,496 ms from a pipeline that was running normally. The meter
    watches wall minus monotonic time, counts every step larger than STEP_S, and leaves out the frames of the
    next HOLD_S, which may carry a stamp from before the step."""

    STEP_S: ClassVar[float] = 0.05  # NTP slews by at most 0.5 ms a second; only a step moves this much
    HOLD_S: ClassVar[float] = 5.0  # longer than any frame stays in the pipeline, late frames included
    KEEP: ClassVar[int] = 2000

    def __init__(self) -> None:
        self.samples_ms: deque[float] = deque(maxlen=self.KEEP)
        self.clock_steps = 0
        self.held = 0  # frames left out after a step
        self._offset: float | None = None
        self._hold_until = float("-inf")

    def add(self, stamp_ns: int, wall: float, mono: float) -> None:
        offset = wall - mono
        if self._offset is not None and abs(offset - self._offset) > self.STEP_S:
            self.clock_steps += 1
            self._hold_until = mono + self.HOLD_S
        self._offset = offset
        if mono < self._hold_until:
            self.held += 1
            return
        self.samples_ms.append(max(0.0, (wall - stamp_ns / NS) * 1000))

    def p99(self) -> float:
        lat = sorted(self.samples_ms)
        return lat[int(0.99 * (len(lat) - 1))] if lat else 0.0


class FloorProjector:
    def __init__(self, site: dict):
        # load-only cameras (no image_to_floor) are detected and tracked but never projected
        self.H = {
            c["id"]: np.array(c["image_to_floor"], dtype=float)
            for c in site["cameras"]
            if c.get("image_to_floor") is not None
        }

    def covers(self, cam: str) -> bool:
        return cam in self.H

    def foot_to_floor(self, cam: str, left: float, top: float, width: float, height: float) -> np.ndarray:
        h = self.H[cam] @ np.array([left + width / 2, top + height, 1.0])
        return h[:2] / h[2]


class BoxLog:
    """Per-camera detector and tracker output, one JSON line per processed frame, for scoring against
    image-space ground truth such as MOT17.

    The frame number comes from the PTS, not nvstreammux's frame_num: frames the scheduler drops never
    reach the muxer, so frame_num counts processed frames only and drifts from the source's numbering.
    """

    def __init__(self, path: Path, fps: float):
        self.f = path.open("a", buffering=1)  # line-buffered: a killed run keeps every frame written so far
        self.fps = fps

    def frame_index(self, pts_ns: int) -> int:
        return round(pts_ns * self.fps / NS) + 1  # MOT numbering starts at 1

    def write(self, cam: str, pts_ns: int, objs: list[tuple[int, float, float, float, float, float]]) -> None:
        """objs: (track id or -1, left, top, width, height, detector confidence)."""
        rows = [[oid, round(x, 1), round(y, 1), round(w, 1), round(h, 1), round(c, 3)] for oid, x, y, w, h, c in objs]
        self.f.write(json.dumps({"cam": cam, "frame": self.frame_index(pts_ns), "pts": pts_ns, "objs": rows}) + "\n")

    def close(self) -> None:
        self.f.close()


_UNIT = np.ones(32) / np.sqrt(32)  # position-only fusion: every track gets the same "appearance"


class TrackHub:
    """Collects per-camera tracker outputs, runs fusion at a fixed tick, counts, and publishes reports."""

    def __init__(
        self,
        site: dict,
        tick_s: float = 0.2,
        report_s: float | None = None,
        track_log: Path | None = None,
        publish=None,
    ):
        self.tick_s = tick_s
        self.report_s = report_s or site.get("report_minutes", 15) * 60
        # live for days: no per-track history and no finished tracks kept (they are for offline scoring)
        self.fusion = Fusion("position", keep_history=False, keep_closed=False)
        self.doors = DoorCounter(
            [
                Door(
                    d["name"],
                    np.array(d["a"], float),
                    np.array(d["b"], float),
                    np.array(d["inward"], float),
                    d.get("count_offset_m", 1.5),
                )
                for d in site["doors"]
            ]
        )
        self.queue = ZoneDwell(np.array(site["queue"]["polygon"], float))
        self.lock = threading.Lock()
        self._latest: dict[tuple[str, int], tuple[float, np.ndarray]] = {}
        self._prev: dict[tuple[str, int], tuple[float, np.ndarray]] = {}
        self._window_start: float | None = None
        self._occ: list[int] = []
        self._qlen: list[int] = []
        self.track_log = track_log.open("a") if track_log else None
        self.publish = publish or (lambda report: None)
        self.reports: list[dict] = []

    def observe(self, cam: str, object_id: int, xy: np.ndarray, t: float) -> None:
        with self.lock:
            self._latest[(cam, int(object_id))] = (t, xy)

    def tick(self, t: float) -> list:
        with self.lock:
            fresh = {k: v for k, v in self._latest.items() if t - v[0] <= self.tick_s * 1.5}
            stale = [k for k, v in self._latest.items() if t - v[0] > 5.0]
            for k in stale:
                self._latest.pop(k)
                self._prev.pop(k, None)
        local = []
        for (cam, oid), (ts, xy) in fresh.items():
            prev = self._prev.get((cam, oid))
            vel = (xy - prev[1]) / max(1e-3, ts - prev[0]) if prev and ts > prev[0] else np.zeros(2)
            self._prev[(cam, oid)] = (ts, xy)
            local.append(
                LocalTrack(
                    cam,
                    oid,
                    np.array([xy[0], xy[1], vel[0], vel[1]]),
                    np.eye(4),
                    _UNIT.copy(),
                    hits=3,
                    confirmed=True,
                    gt=Counter(),
                )
            )
        glob = self.fusion.step(t, local)
        keys = [g.gid for g in glob]
        xy = np.array([g.pos for g in glob]).reshape(-1, 2)
        self.doors.update(zip(keys, xy, strict=True))
        self.doors.forget(self.fusion.just_closed)
        self._qlen.append(self.queue.update(t, keys, xy))
        self._occ.append(len(glob))
        if self.track_log:
            for g in glob:
                self.track_log.write(
                    json.dumps(
                        {"t": round(t, 3), "gid": g.gid, "x": round(float(g.pos[0]), 3), "y": round(float(g.pos[1]), 3)}
                    )
                    + "\n"
                )
        if self._window_start is None:
            self._window_start = t
        if t - self._window_start >= self.report_s:
            self._report(t)
        return glob

    def flush(self, t: float) -> dict | None:
        """Report the open window now (end of a file run), if it has seen a tick."""
        if self._window_start is None or t <= self._window_start:
            return None
        self._report(t)
        return self.reports[-1]

    def _report(self, t: float) -> None:
        assert self._window_start is not None  # set by the first tick
        ins, outs = self.doors.take()
        waits = self.queue.take()
        report = {
            "window_start": round(self._window_start, 1),
            "window_end": round(t, 1),
            "footfall_in": ins,
            "footfall_out": outs,
            "footfall_in_total": sum(ins.values()),
            "occupancy_mean": round(float(np.mean(self._occ)), 1) if self._occ else 0.0,
            "occupancy_peak": int(max(self._occ)) if self._occ else 0,
            "queue_len_mean": round(float(np.mean(self._qlen)), 2) if self._qlen else 0.0,
            "queue_len_max": int(max(self._qlen)) if self._qlen else 0,
            "queue_time_median_s": round(float(np.median(waits)), 1) if waits else None,
            "published_at": time.time(),
        }
        self._occ, self._qlen, self._window_start = [], [], t
        self.reports.append(report)
        self.publish(report)
