import json

from turnstile.budget import Site, budget
from turnstile.sim.relay import PATH_RE
from turnstile.soak import make_schedule, summarize


def test_relay_reads_camera_from_rtsp_request():
    m = PATH_RE.search(b"OPTIONS rtsp://127.0.0.1:9554/cam03_sub RTSP/1.0\r\nCSeq: 1\r\n")
    assert m
    assert m.group(1) == b"cam03_sub"


def test_budget_matches_the_posting():
    # 30 cameras at 2 Mbit/s = 60 Mbit/s, "about 650 GB of video a day"
    b = budget(Site(cams=30, main_mbps=2.0))
    assert 640 <= b["video"]["recording_gb_per_day"] <= 660
    assert b["options"]["A_all_on_site"]["feasible"]
    assert not budget(Site(cams=30, main_mbps=4.0))["options"]["C_main_streams_to_cloud"]["feasible"]


def test_schedule_is_reproducible_and_bounded():
    cams = [f"cam{i:02d}" for i in range(1, 9)]
    a = make_schedule(cams, 1.0, 120, seed=3, stream_mbps=3.0)
    assert a == make_schedule(cams, 1.0, 120, seed=3, stream_mbps=3.0)
    assert all(60 <= s["at"] < 3600 for s in a)


def test_soak_report_separates_explained_from_unexplained(tmp_path):
    schedule = [{"at": 100, "for": 20, "fault": "down", "cams": ["cam01"]}]
    (tmp_path / "schedule.json").write_text(json.dumps(schedule))
    base = {
        "received": 0,
        "processed": 0,
        "skipped": 0,
        "lost_upstream": 0,
        "dropped_queue": 0,
        "dropped_stale": 0,
        "reconnects": 0,
        "lag_s": 0,
    }

    def snap(t, cam01_lost, cam02_lost):
        return {
            "t": t,
            "cams": {
                "cam01": {**base, "received": t * 25, "processed": t * 25, "lost_upstream": cam01_lost},
                "cam02": {**base, "received": t * 25, "processed": t * 25, "dropped_stale": cam02_lost},
            },
            "p99_ms": 10,
            "rss_mb": 100,
            "threads": 20,
            "fds": 30,
        }

    rows = [snap(90, 0, 0), snap(110, 300, 0), snap(130, 500, 0), snap(200, 500, 0), snap(210, 500, 7)]
    (tmp_path / "snapshots.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    rep = summarize(tmp_path)
    assert rep["loss_by_fault"] == {"down": 500}
    assert rep["unexplained_loss_frames"] == 7
    assert rep["unexplained_by_cam"] == {"cam02": 7}


def test_audit_pairs_windows_and_learns_a_band(tmp_path):
    from turnstile.audit import annotate, audit_files

    live = [
        {"window_start": 900.0 * i, "footfall_in_total": 100 + (i % 3), "occupancy_mean": 20.0, "queue_len_mean": 2.0}
        for i in range(20)
    ]
    recount = [
        {"window_start": 900.0 * i + 5, "footfall_in_total": 100, "occupancy_mean": 20.0, "queue_len_mean": 2.0}
        for i in range(20)
    ]
    (tmp_path / "live.jsonl").write_text("\n".join(json.dumps(r) for r in live))
    (tmp_path / "recount.jsonl").write_text("\n".join(json.dumps(r) for r in recount))
    rep = audit_files(tmp_path / "live.jsonl", tmp_path / "recount.jsonl")
    assert rep["paired"] == 20
    ff = rep["bands"]["footfall_in_total"]
    assert ff["band_pct"] == 2.0
    assert ff["bias_pct"] > 0
    assert rep["bands"]["occupancy_mean"]["band_pct"] == 0.0
    out = annotate(live[0], rep["bands"])
    assert out["audit"]["footfall_in_total"]["band_pct"] == 2.0
