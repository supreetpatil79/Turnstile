"""FloorSense on DeepStream: N RTSP cameras on one GPU, compute follows people.

    nvurisrcbin x N (RTSP, auto-reconnect)
      |-- parser src probe:   packet size -> activity scheduler (no decoding needed)
      `-- NVDEC src probe:    drop frames the scheduler did not pick (they never reach the batch)
    nvstreammux (batch N) -> nvinfer (YOLO, TensorRT) -> nvtracker (NvDCF) -> nvdsanalytics
      `-- probe: objects -> floor metres -> cross-camera fusion -> door counts, queue -> reports

Metrics on :9108 use the same names as Turnstile's own pipeline, so `turnstile soak --external`
can drive this app through the fault relay and score it the same way.

    python3 floorsense_ds.py --site site.yaml --policy activity --reports reports.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
import pyds  # noqa: E402
from gi.repository import GLib, Gst  # noqa: E402
from prometheus_client import start_http_server  # noqa: E402
from prometheus_client.core import REGISTRY, CounterMetricFamily, GaugeMetricFamily  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deepstream.app.logic import (  # noqa: E402
    BoxLog,
    FloorProjector,
    LatencyMeter,
    PacketLog,
    SourceState,
    TrackHub,
    compressed_origin,
    mux_is_live,
    process_threads,
    reconnecting_camera,
    rtsp_source_props,
)
from turnstile.site import analytics_config, load_site  # noqa: E402

log = logging.getLogger("floorsense")
DS = "/opt/nvidia/deepstream/deepstream"
UNTRACKED = 0xFFFFFFFFFFFFFFFF
OUTCOMES = ("processed", "skipped", "dropped_queue", "dropped_stale", "lost_upstream")


def make(factory: str, name: str):
    e = Gst.ElementFactory.make(factory, name)
    if e is None:
        raise RuntimeError(f"cannot create {factory}")
    return e


class Metrics:
    """Prometheus collector reading straight from the per-source state on each scrape."""

    def __init__(self, states: list[SourceState], hub: TrackHub):
        self.states, self.hub = states, hub
        self.started = time.time()
        self.last_batch: float | None = None  # armed by the first batch: engine builds can take minutes
        self.latency = LatencyMeter()
        self.ds_line_counts: dict[tuple[str, str], int] = {}

    def collect(self):
        frames = CounterMetricFamily(
            "turnstile_frames", "Frames by camera and final outcome.", labels=["cam", "outcome"]
        )
        rec = CounterMetricFamily("turnstile_received_frames", "Compressed frames received.", labels=["cam"])
        reconnects = CounterMetricFamily("turnstile_reconnects", "Camera reconnects.", labels=["cam"])
        active = GaugeMetricFamily(
            "turnstile_camera_active", "1 while the bitstream says something is moving.", labels=["cam"]
        )
        for s in self.states:
            for k in OUTCOMES:
                frames.add_metric([s.cam, k], s.counts.get(k, 0))
            rec.add_metric([s.cam], s.counts.get("received", 0))
            reconnects.add_metric([s.cam], s.counts.get("reconnects", 0))
            active.add_metric([s.cam], 1.0 if s.active else 0.0)
        yield from (frames, rec, reconnects, active)
        threads = GaugeMetricFamily("process_threads", "OS threads in the pipeline process.")
        threads.add_metric([], process_threads())
        yield threads
        p99 = GaugeMetricFamily("turnstile_latency_p99_ms", "Mux-to-analytics latency, p99 of the last 2000 frames.")
        p99.add_metric([], self.latency.p99())
        yield p99
        steps = CounterMetricFamily(
            "turnstile_clock_steps", "Wall-clock steps seen; latency is not sampled for 5 s after one."
        )
        steps.add_metric([], self.latency.clock_steps)
        yield steps
        ff = CounterMetricFamily("turnstile_footfall_in", "Fused footfall in, per door.", labels=["door"])
        for door, n in self.hub.doors.ins.items():
            ff.add_metric([door], n)
        yield ff
        dsl = GaugeMetricFamily(
            "turnstile_ds_line_crossings", "nvdsanalytics per-camera cumulative line crossings.", labels=["cam", "line"]
        )
        for (cam, line), n in self.ds_line_counts.items():
            dsl.add_metric([cam, line], n)
        yield dsl


def compressed_probe(origin: str):
    def probe(pad, info, state: SourceState):
        buf = info.get_buffer()
        if buf is None:
            return Gst.PadProbeReturn.OK
        key = not buf.has_flags(Gst.BufferFlags.DELTA_UNIT)
        pts = None if buf.pts == Gst.CLOCK_TIME_NONE else buf.pts
        if state.trace is not None:
            state.trace.write(state.cam, origin, -1 if pts is None else pts, buf.get_size(), key)
        # a frame without a timestamp is still a frame: skipping it undercounted received and, through the gap
        # it left, overcounted lost (measured: 761 such frames on a camera throttled to 0.3 Mbit/s for 60 s)
        state.on_compressed(pts, buf.get_size(), key, origin)
        return Gst.PadProbeReturn.OK

    return probe


def decoded_probe(pad, info, state: SourceState):
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK
    if state.trace is not None:
        state.trace.write(state.cam, "decoded", -1 if buf.pts == Gst.CLOCK_TIME_NONE else buf.pts)
    if buf.pts == Gst.CLOCK_TIME_NONE:
        return Gst.PadProbeReturn.OK
    return Gst.PadProbeReturn.OK if state.on_decoded(buf.pts) else Gst.PadProbeReturn.DROP


def on_deep_element(_bin, sub, element, ctx: tuple[SourceState, bool]):
    state, is_rtsp = ctx
    factory = element.get_factory().get_name() if element.get_factory() else ""
    parent = sub.get_factory().get_name() if sub is not None and sub.get_factory() else ""
    origin = compressed_origin(factory, parent, is_rtsp)
    if origin is not None:
        element.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, compressed_probe(origin), state)
    elif factory.startswith("nvv4l2decoder"):
        element.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, decoded_probe, state)


def on_pad_added(_src, pad, mux, idx: int, pace=None):
    caps = pad.get_current_caps() or pad.query_caps()
    if not caps.to_string().startswith("video/x-raw"):
        return
    sink = pace.get_static_pad("sink") if pace is not None else mux.request_pad_simple(f"sink_{idx}")
    if pad.link(sink) != Gst.PadLinkReturn.OK:
        log.error("could not link source %d to the muxer", idx)


def analytics_probe(pad, info, ctx):
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK
    states, cams, proj, hub, metrics, box_log = ctx
    now, mono = time.time(), time.monotonic()
    metrics.last_batch = now
    batch = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
    l_frame = batch.frame_meta_list
    lc_type = pyds.nvds_get_user_meta_type("NVIDIA.DSANALYTICSFRAME.USER_META")
    while l_frame is not None:
        fm = pyds.NvDsFrameMeta.cast(l_frame.data)
        cam = cams[fm.source_id]
        if fm.ntp_timestamp:
            metrics.latency.add(fm.ntp_timestamp, now, mono)
        l_obj = fm.obj_meta_list
        boxes = []
        anyone_tracked = False
        while l_obj is not None:
            om = pyds.NvDsObjectMeta.cast(l_obj.data)
            if om.class_id == 0:
                r = om.rect_params
                tracked = om.object_id != UNTRACKED
                anyone_tracked |= tracked
                if tracked and proj.covers(cam):
                    hub.observe(cam, om.object_id, proj.foot_to_floor(cam, r.left, r.top, r.width, r.height), now)
                if box_log is not None:
                    oid = int(om.object_id) if tracked else -1
                    boxes.append((oid, r.left, r.top, r.width, r.height, om.confidence))
            l_obj = l_obj.next
        states[fm.source_id].on_processed(tracking=anyone_tracked)
        if box_log is not None:
            box_log.write(cam, fm.buf_pts, boxes)
        l_user = fm.frame_user_meta_list
        while l_user is not None:
            um = pyds.NvDsUserMeta.cast(l_user.data)
            if um.base_meta.meta_type == lc_type:
                am = pyds.NvDsAnalyticsFrameMeta.cast(um.user_meta_data)
                for line, n in am.objLCCumCnt.items():
                    metrics.ds_line_counts[(cam, line)] = n
            l_user = l_user.next
        l_frame = l_frame.next
    return Gst.PadProbeReturn.OK


def detector_probe(pad, info, ctx):
    """Raw detector output, before the tracker adjusts boxes or holds new objects on probation."""
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK
    cams, det_log = ctx
    l_frame = pyds.gst_buffer_get_nvds_batch_meta(hash(buf)).frame_meta_list
    while l_frame is not None:
        fm = pyds.NvDsFrameMeta.cast(l_frame.data)
        boxes = []
        l_obj = fm.obj_meta_list
        while l_obj is not None:
            om = pyds.NvDsObjectMeta.cast(l_obj.data)
            if om.class_id == 0:
                r = om.rect_params
                boxes.append((-1, r.left, r.top, r.width, r.height, om.confidence))
            l_obj = l_obj.next
        det_log.write(cams[fm.source_id], fm.buf_pts, boxes)
        l_frame = l_frame.next
    return Gst.PadProbeReturn.OK


def build(
    site: dict,
    args,
    states: list[SourceState],
    hub: TrackHub,
    metrics: Metrics,
    box_log: BoxLog | None,
    det_log: BoxLog | None = None,
):
    cams = [c["id"] for c in site["cameras"]]
    w, h = site["cameras"][0]["image_size"]
    n = len(cams)
    pipeline = Gst.Pipeline.new("floorsense")

    mux = make("nvstreammux", "mux")
    for k, v in {
        "batch-size": n,
        "width": w,
        "height": h,
        "live-source": int(mux_is_live([c["url"] for c in site["cameras"]])),
        "attach-sys-ts": True,
        "batched-push-timeout": int(1e6 / site.get("fps", 25)),
    }.items():
        mux.set_property(k, v)
    pipeline.add(mux)

    for i, cam in enumerate(site["cameras"]):
        src = make("nvurisrcbin", f"src-{cam['id']}")
        src.set_property("uri", cam["url"])
        # the RTSP watchdog's reset carries this id to the muxer; left at its default (-1) the first
        # reconnect segfaults the process
        src.set_property("source-id", i)
        if cam["url"].startswith("rtsp://"):
            for k, v in rtsp_source_props(bool(args.drop_on_latency)).items():
                src.set_property(k, v)
        else:
            # replayed footage loops like a camera; a scoring run plays each file once and ends at EOS
            src.set_property("file-loop", not args.play_once)
        pace = None
        if args.realtime:
            # --realtime: hold each source's frames to their own timestamps before the muxer. Pacing at the
            # sink does not work: nvstreammux stamps each batch one frame interval after the last, so with
            # the scheduler dropping 4 of 5 frames upstream, files played 5x too fast (measured: 1,158
            # frames/s from 9 cameras at stride 5; 231 at stride 1, against 225 real time)
            pace = make("identity", f"pace-{cam['id']}")
            pace.set_property("sync", True)
            pipeline.add(pace)
            pace.get_static_pad("src").link(mux.request_pad_simple(f"sink_{i}"))
        src.connect("pad-added", on_pad_added, mux, i, pace)
        src.connect("deep-element-added", on_deep_element, (states[i], cam["url"].startswith("rtsp://")))
        pipeline.add(src)

    pgie = make("nvinfer", "detector")
    pgie.set_property("config-file-path", args.infer_config)
    pgie.set_property("batch-size", n)
    tracker = make("nvtracker", "tracker")
    tracker.set_property("ll-lib-file", f"{DS}/lib/libnvds_nvmultiobjecttracker.so")
    tracker.set_property("ll-config-file", args.tracker_config)
    tracker.set_property("tracker-width", 640)
    tracker.set_property("tracker-height", 384)
    analytics = make("nvdsanalytics", "analytics")
    analytics_path = Path(args.workdir) / "analytics.txt"
    analytics_path.write_text(analytics_config(site))
    analytics.set_property("config-file", str(analytics_path))
    sink = make("fakesink", "sink")
    # live cameras arrive at their own pace; --realtime paces file sources before the muxer (above)
    sink.set_property("sync", False)
    sink.set_property("async", False)

    for e in (pgie, tracker, analytics, sink):
        pipeline.add(e)
    mux.link(pgie)
    pgie.link(tracker)
    tracker.link(analytics)
    analytics.link(sink)
    analytics.get_static_pad("src").add_probe(
        Gst.PadProbeType.BUFFER, analytics_probe, (states, cams, FloorProjector(site), hub, metrics, box_log)
    )
    if det_log is not None:
        pgie.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, detector_probe, (cams, det_log))
    return pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--policy", choices=("activity", "all"), default="activity")
    ap.add_argument("--stride", type=int, default=5, help="active cameras: run the detector on every Nth frame")
    ap.add_argument("--infer-config", default=str(Path(__file__).resolve().parents[1] / "configs" / "infer_yolo.txt"))
    ap.add_argument("--tracker-config", default=f"{DS}/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml")
    ap.add_argument("--workdir", default="/tmp/floorsense")
    ap.add_argument("--metrics-port", type=int, default=9108)
    ap.add_argument("--reports", default="reports.jsonl", help="15-minute reports, one JSON per line")
    ap.add_argument("--mqtt", help="host:port to also publish reports to (topic floorsense/<site>/reports)")
    ap.add_argument("--track-log", help="fused tracks as JSON lines, for scoring against ground truth")
    ap.add_argument("--box-log", help="per-camera boxes and track ids per processed frame, JSON lines (MOT scoring)")
    ap.add_argument("--det-log", help="the same for the detector's own boxes, before the tracker")
    ap.add_argument("--packet-log", help="every buffer at the ledger's probes, JSON lines (checking the ledger)")
    ap.add_argument("--report-s", type=float, help="report interval override in seconds")
    ap.add_argument("--play-once", action="store_true", help="file sources: play once and exit at the end")
    ap.add_argument("--realtime", action="store_true", help="file sources: play at their frame rate, not flat out")
    ap.add_argument(
        "--drop-on-latency",
        type=int,
        choices=(0, 1),
        default=0,
        help="1: nvurisrcbin's default, drop what a stall holds in the jitter buffer past 200 ms (A/B only)",
    )
    ap.add_argument(
        "--stall-s", type=float, default=30.0, help="exit (and let the supervisor restart) if no batch for this long"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    Path(args.workdir).mkdir(parents=True, exist_ok=True)

    site = load_site(Path(args.site))
    sizes = {tuple(c["image_size"]) for c in site["cameras"]}
    if len(sizes) != 1:
        raise SystemExit("all cameras must share one analytics stream size (the muxer resolution)")
    states = [
        SourceState(c["id"], site.get("fps", 25), args.policy, args.stride, c.get("empty_bytes"))
        for c in site["cameras"]
    ]

    reports_path = Path(args.reports)

    def append_report(report: dict) -> None:
        # one write every 15 minutes: open per write, so nothing stays open and log rotation just works
        with reports_path.open("a") as f:
            f.write(json.dumps(report) + "\n")

    publishers = [append_report]
    if args.mqtt:
        import paho.mqtt.client as mqtt

        host, port = args.mqtt.split(":")
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.connect_async(host, int(port))
        client.loop_start()
        topic = f"floorsense/{site['site']}/reports"
        publishers.append(lambda r: client.publish(topic, json.dumps(r), qos=1))
    hub = TrackHub(
        site,
        report_s=args.report_s,
        track_log=Path(args.track_log) if args.track_log else None,
        publish=lambda r: [p(r) for p in publishers],
    )

    metrics = Metrics(states, hub)
    REGISTRY.register(metrics)
    start_http_server(args.metrics_port)

    Gst.init(None)
    box_log = BoxLog(Path(args.box_log), site.get("fps", 25)) if args.box_log else None
    det_log = BoxLog(Path(args.det_log), site.get("fps", 25)) if args.det_log else None
    trace = PacketLog(Path(args.packet_log)) if args.packet_log else None
    for s in states:
        s.trace = trace
    pipeline = build(site, args, states, hub, metrics, box_log, det_log)
    loop = GLib.MainLoop()

    by_cam = {s.cam: s for s in states}

    def on_bus(_bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            err, _dbg = msg.parse_error()
            src = msg.src.get_name() if msg.src else "?"
            # a camera erroring is routine (nvurisrcbin reconnects); anything else is fatal
            log.error("%s: %s", src, err.message)
            if not src.startswith("src-"):
                loop.quit()
        elif msg.type == Gst.MessageType.WARNING:
            err, _dbg = msg.parse_warning()
            cam = reconnecting_camera(msg.src.get_name() if msg.src else "", err.message)
            if cam in by_cam:
                by_cam[cam].on_reconnect()
                log.warning("%s: %s", cam, err.message)
        elif msg.type == Gst.MessageType.EOS:
            loop.quit()
        return True

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_bus)

    def tick():
        hub.tick(time.time())
        if metrics.last_batch is not None and time.time() - metrics.last_batch > args.stall_s:
            log.error("no batch for %.0f s: exiting so the supervisor restarts the pipeline", args.stall_s)
            loop.quit()
            return False
        return True

    GLib.timeout_add(int(hub.tick_s * 1000), tick)
    pipeline.set_state(Gst.State.PLAYING)
    log.info("running %d cameras, policy=%s, metrics :%d", len(states), args.policy, args.metrics_port)
    try:
        loop.run()
    finally:
        pipeline.set_state(Gst.State.NULL)
        if args.play_once:
            hub.flush(time.time())  # the partial last window is the whole result of a file run
        for log_file in (box_log, det_log, trace):
            if log_file is not None:
                log_file.close()
    stalled = metrics.last_batch is not None and time.time() - metrics.last_batch > args.stall_s
    sys.exit(1 if stalled else 0)


if __name__ == "__main__":
    main()
