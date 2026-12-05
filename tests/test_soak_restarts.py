"""A restarted pipeline must show up in the soak report as a restart, with its gap charged, never hidden."""

import json

from turnstile.soak import stitch_restarts, summarize

KEYS = ("received", "processed", "skipped", "lost_upstream", "dropped_queue", "dropped_stale", "reconnects")


def snap(t, received, start_time=1000.0, rss=100.0):
    cam = dict.fromkeys(KEYS, 0)
    cam.update(received=received, processed=received, lag_s=0.0)
    row = {"t": t, "cams": {"cam01": cam}, "p99_ms": 10, "rss_mb": rss, "threads": 20, "fds": 30}
    if start_time is not None:
        row["start_time"] = start_time
    return row


def write(tmp_path, rows, events=()):
    (tmp_path / "schedule.json").write_text("[]")
    (tmp_path / "snapshots.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_clean_run_reports_zero_restarts(tmp_path):
    write(tmp_path, [snap(10, 250), snap(20, 500), snap(30, 750)])
    rep = summarize(tmp_path)
    assert rep["restarts"] == 0
    assert rep["restart_loss_frames_upper"] == 0
    assert rep["frames"]["processed"] == 750
    assert rep["processed_pct"] == 100.0


def test_restart_detected_from_process_start_time_and_counters_stitched(tmp_path):
    # process 1 counts to 500 by t=20; the container restarts; process 2 (started later) has 100 by t=40
    rows = [snap(10, 250), snap(20, 500), snap(40, 100, start_time=1035.0), snap(50, 350, start_time=1035.0)]
    events = [{"t": 30.0, "event": "pipeline_unreachable", "error": "connection refused"}]
    write(tmp_path, rows, events)
    rep = summarize(tmp_path)
    assert rep["restarts"] == 1
    assert rep["pipeline_unreachable_samples"] == 1
    # totals keep both processes: 500 + 350 received and processed
    assert rep["frames"]["received"] == 850
    assert rep["frames"]["processed"] == 850
    # gap 20 s at 25 fps = 500 frames expected, the new process saw 100 of them
    ev = rep["restart_events"][0]
    assert ev["gap_s"] == 20.0
    assert ev["lost_frames_upper"] == 400
    assert rep["restart_loss_frames_upper"] == 400
    # restart loss is its own category: neither fault-explained nor hidden in the processed share
    assert rep["unexplained_loss_frames"] == 0
    assert rep["processed_pct"] == round(100 * 850 / (850 + 400), 3)


def test_restart_detected_from_counters_when_start_time_is_missing():
    rows = [snap(10, 250, start_time=None), snap(20, 500, start_time=None), snap(30, 50, start_time=None)]
    out, restarts = stitch_restarts(rows, fps=25.0)
    assert len(restarts) == 1
    assert [r["cams"]["cam01"]["received"] for r in out] == [250, 500, 550]


def test_leak_slope_ignores_the_restart_drop(tmp_path):
    # memory falls from 400 MB to 100 MB at the restart, then is flat: no leak in the current process
    before = [snap(t, 25 * t, rss=100 + t / 10) for t in range(10, 3000, 10)]
    after = [snap(t, 25 * (t - 3000), start_time=4000.0, rss=100.0) for t in range(3010, 4500, 10)]
    write(tmp_path, before + after)
    rep = summarize(tmp_path)
    assert rep["restarts"] == 1
    assert rep["leak_window_start_t"] > 3000
    assert rep["rss_mb"]["slope_mb_per_h"] == 0.0


def test_loss_while_connecting_is_startup_loss_not_unexplained(tmp_path):
    def lossy(t, received, lost):
        row = snap(t, received)
        row["cams"]["cam01"]["lost_upstream"] = lost
        return row

    # 40 frames lost while the pipeline connects (before the 60 s fault-free start), 10 more later
    write(tmp_path, [lossy(10, 100, 0), lossy(20, 300, 40), lossy(70, 1500, 40), lossy(80, 1740, 50)])
    (tmp_path / "config.json").write_text(json.dumps({"warmup_s": 60.0}))
    rep = summarize(tmp_path)
    assert rep["startup_loss_frames"] == 40
    assert rep["unexplained_loss_frames"] == 10  # after start-up a clean interval's loss is unexplained
    assert rep["frames"]["lost_upstream"] == 50  # and the totals still carry all of it


def test_without_a_startup_window_all_clean_loss_is_unexplained(tmp_path):
    rows = [snap(10, 100), snap(20, 300)]
    rows[1]["cams"]["cam01"]["lost_upstream"] = 40
    write(tmp_path, rows)
    rep = summarize(tmp_path)
    assert rep["startup_loss_frames"] == 0
    assert rep["unexplained_loss_frames"] == 40


def test_loss_the_ledger_confirms_late_is_charged_to_the_fault(tmp_path):
    from turnstile.soak import LEDGER_LATE_S, TAIL_S

    def lossy(t, received, lost):
        row = snap(t, received)
        row["cams"]["cam01"]["lost_upstream"] = lost
        return row

    # a 10 s stall ends at t=110; the ledger confirms its last holes LEDGER_LATE_S later, past TAIL_S
    end = 110.0
    late = end + TAIL_S + LEDGER_LATE_S / 2
    much_later = end + TAIL_S + LEDGER_LATE_S + 10
    rows = [lossy(90, 2000, 0), lossy(late - 1, 3000, 0), lossy(late, 3025, 30), lossy(much_later, 4000, 30)]
    rows += [lossy(much_later + 10, 4250, 35)]
    write(tmp_path, rows)
    (tmp_path / "schedule.json").write_text(
        json.dumps([{"at": 100.0, "for": 10.0, "fault": "stall", "cams": ["cam01"]}])
    )
    rep = summarize(tmp_path)
    assert rep["loss_by_fault"] == {"stall": 30}
    assert rep["unexplained_loss_frames"] == 5  # well after the window: still unexplained
