"""End to end: real camera processes, a real RTSP server, the real pipeline, the fault relay."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from turnstile.pipeline.run import Config, Pipeline
from turnstile.sim import clips
from turnstile.sim.building import Building
from turnstile.sim.relay import Relay

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def clip_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("clips")
    main = clips.synthetic(d / "main.mp4", seconds=6, size="640x360", bitrate="1M")
    sub = clips.synthetic(d / "sub.mp4", seconds=6, size="320x180", bitrate="256k")
    return main, sub


def _run(urls: dict[str, str], seconds: float) -> dict:
    pipe = Pipeline(Config(urls=urls, detector="null", workers=1))
    try:
        time.sleep(seconds)
        return pipe.ledger.snapshot()
    finally:
        pipe.close()


def test_every_frame_is_processed_on_a_clean_network(clip_pair: tuple[Path, Path]) -> None:
    main, sub = clip_pair
    with Building([main], 2, rtsp_port=18554, api="http://127.0.0.1:19997", sub_clips=[sub]) as b:
        snap = _run(b.urls(stream="sub", port=18554), seconds=6)
    t = snap["totals"]
    assert t["received"] > 2 * 25 * 3  # both cameras delivered at least ~3 s of frames
    assert t["lost_upstream"] == 0
    assert t["dropped_queue"] + t["dropped_stale"] == 0
    assert t["processed"] + t["in_flight"] == t["received"]


def test_a_cut_link_is_charged_as_lost_and_recovers(clip_pair: tuple[Path, Path], tmp_path: Path) -> None:
    main, sub = clip_pair
    schedule = [{"at": 3, "for": 3, "fault": "down", "cams": ["cam01"]}]
    with Building([main], 2, rtsp_port=18554, api="http://127.0.0.1:19997", sub_clips=[sub]) as b:
        relay = Relay(19554, ("127.0.0.1", 18554), schedule, tmp_path / "events.jsonl")
        threading.Thread(target=lambda: asyncio.run(relay.serve()), daemon=True).start()
        time.sleep(0.3)
        snap = _run(b.urls(stream="sub", port=19554), seconds=12)
    cut, clean = snap["cams"]["cam01"], snap["cams"]["cam02"]
    assert cut["reconnects"] >= 1
    assert cut["lost_upstream"] >= 3 * 25  # at least the 3 s the link was down
    assert clean["lost_upstream"] == 0
    assert cut["received"] > 0  # it came back


def test_a_frozen_link_times_out_and_reconnects(clip_pair: tuple[Path, Path], tmp_path: Path) -> None:
    # the socket stays open but no bytes arrive: only the read timeout (5 s) can notice
    main, sub = clip_pair
    schedule = [{"at": 3, "for": 8, "fault": "stall", "cams": ["cam01"]}]
    with Building([main], 2, rtsp_port=18554, api="http://127.0.0.1:19997", sub_clips=[sub]) as b:
        relay = Relay(19555, ("127.0.0.1", 18554), schedule, tmp_path / "events.jsonl")
        threading.Thread(target=lambda: asyncio.run(relay.serve()), daemon=True).start()
        time.sleep(0.3)
        snap = _run(b.urls(stream="sub", port=19555), seconds=18)
    frozen, clean = snap["cams"]["cam01"], snap["cams"]["cam02"]
    assert frozen["reconnects"] >= 1
    assert frozen["received"] > 25 * 5  # before the stall and again after it
    assert clean["lost_upstream"] == 0
