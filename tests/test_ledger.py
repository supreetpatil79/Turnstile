from turnstile.pipeline.ingest import Backoff
from turnstile.pipeline.ledger import Ledger


def test_every_frame_lands_in_one_bucket():
    led = Ledger(25)
    t = 100.0
    for i in range(10):
        led.received("cam01", i * 0.04, t + i * 0.04)
    led.mark("cam01", "skipped", 2)
    led.mark("cam01", "dropped_queue", 1)
    led.mark("cam01", "dropped_stale", 1)
    for _ in range(5):
        led.processed("cam01", 0.05)
    row = led.snapshot()["cams"]["cam01"]
    assert row["received"] == 10
    assert row["processed"] + row["skipped"] + row["dropped_queue"] + row["dropped_stale"] + row["in_flight"] == 10
    assert row["in_flight"] == 1


def test_pts_gap_counts_lost_frames():
    led = Ledger(25)
    led.received("cam01", 0.00, 1.00)
    led.received("cam01", 0.04, 1.04)
    led.received("cam01", 0.20, 1.20)  # frames at 0.08, 0.12, 0.16 never arrived
    assert led.snapshot()["cams"]["cam01"]["lost_upstream"] == 3


def test_pts_gap_is_a_skip_in_keyframe_mode():
    led = Ledger(25)
    led.received("cam01", 0.0, 1.0, gaps_are_skips=True)
    led.received("cam01", 2.0, 3.0, gaps_are_skips=True)
    row = led.snapshot()["cams"]["cam01"]
    assert row["skipped"] == 49
    assert row["lost_upstream"] == 0


def test_lag_is_measured_from_the_live_edge():
    led = Ledger(25)
    # probe buffer released in a burst, then steady
    led.received("cam01", 0.00, 10.00)
    led.received("cam01", 1.00, 10.01)
    led.received("cam01", 2.00, 11.01)
    assert led.snapshot()["cams"]["cam01"]["lag_s"] == 0.0
    # decode falls 0.5 s behind
    cap = led.received("cam01", 3.00, 12.51)
    assert abs(led.snapshot()["cams"]["cam01"]["lag_s"] - 0.5) < 1e-9
    assert abs(cap - 12.01) < 1e-9  # estimated capture time = live edge + pts


def test_outage_charges_frames_and_resets_edge():
    led = Ledger(25)
    led.received("cam01", 0.0, 1.0)
    led.outage("cam01", 4.0)
    row = led.snapshot()["cams"]["cam01"]
    assert row["lost_upstream"] == 100
    assert row["reconnects"] == 1


def test_drain_and_merge_round_trip():
    child, parent = Ledger(25), Ledger(25)
    for i in range(5):
        child.received("cam02", i * 0.04, 50 + i * 0.04)
    child.mark("cam02", "dropped_queue")
    parent.merge(child.drain())
    parent.merge(child.drain())  # second drain is empty
    row = parent.snapshot()["cams"]["cam02"]
    assert row["received"] == 5
    assert row["dropped_queue"] == 1


def test_backoff_retries_fast_then_backs_off():
    b = Backoff(fast_retries=3, fast_s=0.25, max_s=4.0)
    waits = [b.next() for _ in range(10)]
    assert waits[:3] == [0.25, 0.25, 0.25]
    assert all(w <= 4.0 * 1.25 for w in waits)
    assert waits[-1] > 2.0
    b.reset()
    assert b.next() == 0.25
