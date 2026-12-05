import json

import numpy as np

from deepstream.app.logic import (
    NS,
    BoxLog,
    FloorProjector,
    LatencyMeter,
    SourceState,
    TrackHub,
    compressed_origin,
    mux_is_live,
    process_threads,
    reconnecting_camera,
    rtsp_source_props,
)
from turnstile.sched.activity import ActivityDetector, CameraScheduler, calibrate_empty
from turnstile.site import analytics_config, clip_polygon, export_site
from turnstile.world.layout import mall_atrium

FPS = 25


def _gop(n_gops, p_size, key_size=7000, gop=50):
    for _ in range(n_gops):
        yield key_size, True
        for _ in range(gop - 1):
            yield p_size, False


def test_uncalibrated_detector_fails_open():
    det = ActivityDetector(FPS)
    assert all(det.update(s, k) for s, k in _gop(2, 64))


def test_calibrated_detector_sleeps_when_empty_and_wakes_on_motion():
    det = ActivityDetector(FPS, empty_bytes=64)
    states = [det.update(s, k) for s, k in _gop(4, 64)]
    assert not any(states[50:])
    woke = [det.update(150, False) for _ in range(3)]
    assert woke[-1]


def test_detector_goes_back_to_sleep_after_hold():
    det = ActivityDetector(FPS, empty_bytes=64)
    for _ in range(10):
        det.update(200, False)
    assert det.active
    for _ in range(int(4.5 * FPS)):
        det.update(64, False)
    assert not det.active


def test_calibrate_empty_ignores_keyframes():
    assert calibrate_empty([7000, 60, 64, 70, 7100], [True, False, False, False, True]) == 64


def test_idle_camera_decodes_keyframes_only():
    s = CameraScheduler(FPS, "activity", empty_bytes=64)
    ds = [s.on_packet(sz, k) for sz, k in _gop(4, 64)]
    assert sum(d.decode for d in ds) == 4
    assert sum(d.infer for d in ds) == 4


def test_wake_mid_gop_decodes_the_backlog_and_infers_at_once():
    s = CameraScheduler(FPS, "activity", empty_bytes=64)
    for sz, k in _gop(2, 64):
        s.on_packet(sz, k)
    s.on_packet(7000, True)  # keyframe, decoded
    for _ in range(20):
        s.on_packet(64, False)  # idle P-frames, held back
    decisions = [s.on_packet(400, False) for _ in range(3)]
    first = next(d for d in decisions if d.decode)
    assert first.decode > 20
    assert first.infer


def test_tracker_hold_keeps_camera_awake_without_motion():
    s = CameraScheduler(FPS, "activity", empty_bytes=64)
    s.hold = True
    ds = [s.on_packet(sz, k) for sz, k in _gop(2, 64)]
    assert sum(d.infer for d in ds) >= 2 * 50 // 5 - 2


def test_standard_policy_infers_every_fifth_frame():
    s = CameraScheduler(FPS, "all")
    ds = [s.on_packet(sz, k) for sz, k in _gop(2, 64)]
    assert sum(d.decode for d in ds) == 100
    assert sum(d.infer for d in ds) == 20


def test_source_state_ledger_and_gating():
    st = SourceState("cam01", FPS, "activity", empty_bytes=64)
    step = NS // FPS
    pts = 0
    for size, key in _gop(2, 64):
        st.on_compressed(pts, size, key)
        st.on_decoded(pts)
        pts += step
    pts += 10 * step  # ten frames never arrived
    st.on_compressed(pts, 7000, True)
    assert st.on_decoded(pts) is True
    c = st.counts
    assert c["received"] == 101
    assert c["skipped"] == 98  # idle: only the three keyframes pass
    assert c["lost_upstream"] == 0  # a hole waits LATE_S for frames that are only late
    for k in range(1, round(SourceState.LATE_S * FPS) + 1):
        st.on_compressed(pts + k * step, 64, False)
    assert c["lost_upstream"] == 10


def test_frames_without_a_timestamp_are_received_not_lost():
    # a throttled link: the parser hands over frames 10-14 with no PTS, then timestamps resume
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    for k in range(10):
        st.on_compressed(k * step, 1000, k == 0)
    for _ in range(5):
        st.on_compressed(None, 1000, False)
    for k in range(15, 400):
        st.on_compressed(k * step, 1000, False)
    assert st.counts["received"] == 400
    assert st.counts["lost_upstream"] == 0


def test_frames_stamped_by_arrival_fill_the_holes_their_burst_left():
    # a congested link: a burst arrives after a pause, stamped by arrival, so numbers jump and then repeat
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    burst = [10, 10, 11, 11, 11, 12, 13, 13]  # frames 3-9 and 12-13's twins: 8 frames for numbers 3..13
    order = [0, 1, 2, *burst, 14, 15, 16, *range(17, 400)]
    for k in order:
        st.on_compressed(k * step, 1000, k == 0)
    assert st.counts["received"] == len(order)
    assert st.counts["lost_upstream"] == 3  # numbers 3..13 are 11 frames; 8 arrived


def test_a_frame_stamped_early_fills_the_hole_it_leaves():
    # an untouched camera, every frame received, counted 13 lost in 10 minutes: frame 101 came stamped as
    # 100, a number already seen, and the hole at 101 opened only when 102 arrived
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    order = [*range(101), 100, *range(102, 600)]
    for k in order:
        st.on_compressed(k * step, 1000, k == 0)
    assert st.counts["received"] == len(order) == 600
    assert st.counts["lost_upstream"] == 0


def test_an_early_frame_fills_one_hole_and_only_for_a_while():
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    # one early frame, then two frames missing: one hole is the early frame's, the other is lost
    order = [*range(101), 100, *range(103, 400)]
    # a repeated number 12 s before a real loss at 700 does not hide it
    order += [399, *range(400, 700), *range(701, 1000)]
    for k in order:
        st.on_compressed(k * step, 1000, k == 0)
    assert st.counts["lost_upstream"] == 2


def test_a_frame_without_a_timestamp_fills_the_oldest_hole():
    # frames 10-12 are late: 13 onwards arrive first, then the three late ones with no PTS
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    for k in range(10):
        st.on_compressed(k * step, 1000, k == 0)
    for k in range(13, 20):
        st.on_compressed(k * step, 1000, False)
    for _ in range(3):
        st.on_compressed(None, 1000, False)
    for k in range(20, 400):
        st.on_compressed(k * step, 1000, False)
    assert st.counts["received"] == 400
    assert st.counts["lost_upstream"] == 0


def test_a_late_frame_fills_its_hole_and_a_missing_one_stays_lost():
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    horizon = round(SourceState.LATE_S * 25)
    # 3 and 4 late; 40 and 41 never arrive
    order = [0, 1, 2, 5, 6, 3, 4, *range(7, 40), *range(42, 42 + horizon + 10)]
    for k in order:
        st.on_compressed(k * step, 1000, k == 0)
    assert st.counts["received"] == len(order)
    assert st.counts["lost_upstream"] == 2


def test_holes_still_open_at_a_reconnect_count_as_lost():
    st = SourceState("cam01", 25, "all", stride=1)
    step = NS // 25
    for k in [*range(10), *range(13, 20)]:
        st.on_compressed(k * step, 1000, k == 0)
    assert st.counts["lost_upstream"] == 0
    st.on_reconnect()
    assert st.counts["lost_upstream"] == 3
    st.on_compressed(500 * step, 1000, True)  # the outage itself is not counted as lost (reconnects are)
    st.on_compressed(501 * step, 1000, False)
    assert st.counts["lost_upstream"] == 3


def test_source_state_prefers_parser_over_depayloader():
    st = SourceState("cam01", FPS, "all")
    st.on_compressed(0, 7000, True, origin="depay")
    st.on_compressed(NS // FPS, 64, False, origin="parser")
    st.on_compressed(2 * NS // FPS, 64, False, origin="depay")  # ignored once a parser is seen
    assert st.counts["received"] == 2


def test_unknown_decoded_frame_passes():
    st = SourceState("cam01", FPS, "activity", empty_bytes=64)
    assert st.on_decoded(123456) is True


def _site():
    layout = mall_atrium()
    return layout, export_site(layout, {c.name: f"rtsp://x/{c.name}_sub" for c in layout.cameras})


def test_projector_matches_camera_model():
    layout, site = _site()
    cam = layout.cameras[0]
    floor = np.array([20.0, 21.0])
    foot, _ = cam.project(np.array([[*floor, 0.0]]))
    foot = foot[0] * (640 / 1920)
    got = FloorProjector(site).foot_to_floor("cam01", foot[0] - 10, foot[1] - 60, 20, 60)
    assert np.allclose(got, floor, atol=1e-6)


def test_track_hub_counts_one_person_seen_by_two_cameras_once():
    _, site = _site()
    hub = TrackHub(site, report_s=1e9)
    t = 0.0
    for y in np.linspace(24.5, 19.0, 30):  # walk in through the north door, seen by cam01 and cam09
        hub.observe("cam01", 7, np.array([20.0, y]), t)
        hub.observe("cam09", 3, np.array([20.05, y + 0.05]), t)
        hub.tick(t)
        t += 0.2
    assert dict(hub.doors.ins) == {"north": 1}


def test_track_hub_publishes_reports():
    _, site = _site()
    got = []
    hub = TrackHub(site, report_s=1.0, publish=got.append)
    for k in range(12):
        hub.tick(k * 0.2)
    assert got
    assert "footfall_in" in got[0]


def test_track_hub_flush_reports_the_open_window_once():
    _, site = _site()
    got = []
    hub = TrackHub(site, report_s=1e9, publish=got.append)
    assert hub.flush(5.0) is None  # nothing ticked yet: nothing to report
    t = 0.0
    for y in np.linspace(24.5, 19.0, 30):
        hub.observe("cam01", 7, np.array([20.0, y]), t)
        hub.tick(t)
        t += 0.2
    report = hub.flush(t)
    assert report is not None
    assert report["footfall_in_total"] == 1
    assert got == [report]
    assert hub.flush(t) is None  # the window was closed by the flush


def test_analytics_config_has_door_lines_and_queue():
    _, site = _site()
    cfg = analytics_config(site)
    assert "[line-crossing-stream-0]" in cfg
    assert "line-crossing-north=" in cfg
    assert "[roi-filtering-stream-3]" in cfg


def test_load_only_cameras_are_tracked_but_never_projected():
    layout = mall_atrium()
    urls = {c.name: f"rtsp://x/{c.name}_sub" for c in layout.cameras}
    site = export_site(layout, urls, load_only={"cam10": "rtsp://x/cam10_sub"})
    assert [c["id"] for c in site["cameras"]][-1] == "cam10"
    proj = FloorProjector(site)
    assert proj.covers("cam01")
    assert not proj.covers("cam10")
    cfg = analytics_config(site)
    assert "stream-9]" not in cfg  # cam10 is stream 9: no door lines or queue for it
    assert "[line-crossing-stream-0]" in cfg


def test_process_threads_reads_os_threads(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython3\nThreads:\t57\nVmRSS:\t1000 kB\n")
    assert process_threads(status) == 57
    assert process_threads(tmp_path / "missing") >= 1  # no /proc (macOS): Python's own threads


def test_rtsp_frames_are_counted_at_one_parser_only():
    # nvurisrcbin's RTSP branch: depay -> parser -> tee -> decodebin, which adds a second h264parse
    assert compressed_origin("rtph264depay", "nvurisrcbin", is_rtsp=True) == "depay"
    assert compressed_origin("h264parse", "nvurisrcbin", is_rtsp=True) == "parser"
    assert compressed_origin("h264parse", "decodebin", is_rtsp=True) is None
    # a file source has only the decodebin's parser
    assert compressed_origin("h264parse", "decodebin", is_rtsp=False) == "parser"
    assert compressed_origin("queue", "nvurisrcbin", is_rtsp=True) is None


def test_one_parser_gives_one_count_per_frame_and_no_false_losses():
    s = SourceState("cam01", 25, "all", stride=5)
    for k in range(50):
        s.on_compressed(k * NS // 25, 1000, k % 25 == 0, "depay")
        s.on_compressed(k * NS // 25, 1000, k % 25 == 0, "parser")
    assert s.counts["received"] == 50
    assert s.counts["lost_upstream"] == 0


def test_box_log_numbers_frames_from_pts_not_from_the_muxer(tmp_path):
    log = BoxLog(tmp_path / "boxes.jsonl", fps=30)
    # stride 5: the scheduler passes source frames 1, 6, 11 (pts 0, 5/30 s, 10/30 s); the muxer saw 3 frames
    for k in (0, 5, 10):
        log.write("cam01", k * NS // 30, [(7, 10.04, 20.0, 30.0, 60.0, 0.91234), (-1, 0, 0, 5, 5, 0.3)])
    log.close()
    rows = [json.loads(line) for line in (tmp_path / "boxes.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in rows] == [1, 6, 11]
    assert rows[0]["objs"][0] == [7, 10.0, 20.0, 30.0, 60.0, 0.912]
    assert rows[0]["objs"][1][0] == -1  # detected but not (yet) tracked


def test_clip_polygon():
    sq = np.array([[-10, -10], [50, -10], [50, 50], [-10, 50.0]])
    out = clip_polygon(sq, 40, 30)
    assert out[:, 0].min() >= 0
    assert out[:, 0].max() <= 39
    assert out[:, 1].max() <= 29
    assert len(clip_polygon(np.array([[100, 100], [120, 100], [110, 120.0]]), 40, 30)) == 0


def test_reconnect_warning_from_nvurisrcbin_names_the_camera():
    text = "No data from source since last 10 sec. Trying reconnection"  # gstdsnvurisrcbin.cpp, DeepStream 7.1
    assert reconnecting_camera("src-cam07", text) == "cam07"
    assert reconnecting_camera("src-cam07", "Internal data stream error.") is None
    assert reconnecting_camera("detector", text) is None


def test_reconnect_is_counted_and_the_outage_is_not_charged_as_upstream_loss():
    s = SourceState("cam01", FPS, policy="all", stride=1)
    step = NS // FPS
    for k in range(10):
        s.on_compressed(k * step, 800, k == 0)
    s.on_reconnect()
    for k in range(500, 510):  # RTSP timestamps after a reconnect have nothing to do with the old ones
        s.on_compressed(k * step, 800, k == 500)
    assert s.counts["reconnects"] == 1
    assert s.counts["lost_upstream"] == 0
    assert s.counts["received"] == 20


def test_a_tracked_person_keeps_an_idle_camera_awake():
    s = SourceState("cam01", FPS, policy="activity", stride=5, empty_bytes=300.0)
    step, pts = NS // FPS, 0

    def gop_through_detector(p_size):
        nonlocal pts
        passed = 0
        for size, key in _gop(1, p_size):
            s.on_compressed(pts, size, key)
            passed += s.on_decoded(pts)
            pts += step
        return passed

    for _ in range(4):
        idle = gop_through_detector(300)  # the empty-scene size: no motion
    assert idle == 1  # keyframes only
    s.on_processed(tracking=True)  # someone standing still, held by the tracker
    assert gop_through_detector(300) == 10  # keyframe + every 5th frame of the 50-frame GOP
    assert s.active
    s.on_processed(tracking=False)  # they left
    assert gop_through_detector(300) == 1


def test_the_muxer_is_live_for_cameras_and_not_for_files():
    assert mux_is_live(["rtsp://relay:9554/cam01_sub", "rtsp://relay:9554/cam02_sub"])
    assert not mux_is_live(["file:///media/world/cam01.mp4", "file:///media/world/cam02.mp4"])
    assert mux_is_live(["file:///media/world/cam01.mp4", "rtsp://relay:9554/cam02_sub"])  # any camera: live


def test_cameras_keep_late_packets_instead_of_dropping_them():
    # nvurisrcbin drops what a stall leaves in the jitter buffer unless told not to; one camera reconnecting
    # then cost every other camera frames
    props = rtsp_source_props()
    assert props["drop-on-latency"] is False
    assert props["select-rtp-protocol"] == 4  # TCP: the relay carries one connection per camera
    assert props["rtsp-reconnect-interval"] * 1000 > 2 * props["latency"]
    assert rtsp_source_props(drop_on_latency=True)["drop-on-latency"] is True


def test_track_hub_state_stays_bounded_over_many_people():
    # people walk through the north door one after another for a simulated hour; the hub must not keep
    # anything per person once they are gone (it ran for days and grew by about 290 MB an hour)
    _, site = _site()
    hub = TrackHub(site, report_s=1e9)
    t = 0.0
    for person in range(600):
        for y in np.linspace(24.5, 19.0, 15):
            hub.observe("cam01", person, np.array([20.0, y]), t)
            hub.tick(t)
            t += 0.2
        t += 6.0  # gone long enough for fusion to close them
    hub.tick(t)
    assert sum(hub.doors.ins.values()) == 600
    assert not hub.fusion.closed
    assert len(hub.fusion.active) <= 2
    assert all(not g.history for g in hub.fusion.active.values())
    assert len(hub.fusion.alias) <= 2
    assert len(hub.doors.side) <= 4


def _feed(meter: LatencyMeter, seconds: float, mono: float, offset: float, lat_s: float, fps: float = 750.0) -> float:
    """Frames through the pipeline at `fps`, each lat_s from muxer to analytics, on a clock that reads
    `offset` ahead of monotonic time; returns monotonic time at the end."""
    for _ in range(int(seconds * fps)):
        mono += 1 / fps
        wall = mono + offset
        meter.add(int((wall - lat_s) * NS), wall, mono)
    return mono


def test_a_wall_clock_step_does_not_read_as_latency():
    # the host's time service stepped the clock 9.4 s forward under a soak, and frames stamped by the muxer
    # before the step were measured after it: one window read a p99 of 9,496 ms
    m = LatencyMeter()
    offset = 1.7964e9
    mono = _feed(m, 4.0, 1000.0, offset, 0.03)
    for _ in range(25):  # in flight across the step
        mono += 1 / 750
        m.add(int((mono + offset - 0.03) * NS), mono + offset + 9.446, mono)
    mono = _feed(m, 1.0, mono, offset + 9.446, 0.03)
    # unguarded, those 25 frames are 1.25% of the last 2000 and the p99 reads 9,476 ms
    assert 29 < m.p99() < 31
    assert m.clock_steps == 1
    _feed(m, 8.0, mono, offset + 9.446, 0.03)
    assert 25 <= m.held <= 5.0 * 750 + 25
    assert 29 < m.p99() < 31
    assert len(m.samples_ms) == m.KEEP  # measuring again after the hold


def test_a_backward_clock_step_is_counted_and_slewing_is_not_a_step():
    m = LatencyMeter()
    mono = _feed(m, 1.0, 50.0, 1.0e9, 0.05)
    mono = _feed(m, 1.0, mono, 1.0e9 - 2.0, 0.05)
    assert m.clock_steps == 1
    # NTP slewing moves the clock at most 0.5 ms a second: never a step, nothing held
    s = LatencyMeter()
    for k in range(20):
        mono = _feed(s, 1.0, mono, 1.0e9 + 0.0005 * k, 0.05)
    assert s.clock_steps == 0
    assert s.held == 0
    assert 49 < s.p99() < 51
