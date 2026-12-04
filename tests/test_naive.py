import threading
import time

import numpy as np

from turnstile.pipeline.ingest import ReaderOptions
from turnstile.pipeline.ledger import Ledger
from turnstile.pipeline.naive import NaiveReader


def test_naive_reader_runs_the_detector_inline_on_each_frame():
    calls = []

    def det(images):
        calls.append(len(images))
        return [[[0.0, 0.0, 10.0, 20.0], [5.0, 5.0, 15.0, 30.0]]]

    ledger = Ledger(25.0)
    reader = NaiveReader("cam01", "rtsp://x/cam01", det, ledger, threading.Event(), ReaderOptions())
    assert reader._reformat["format"] == "bgr24"
    frame = np.zeros((360, 640, 3), np.uint8)
    for _ in range(3):
        reader.sink("cam01", None, time.monotonic(), time.monotonic(), frame)
    assert calls == [1, 1, 1]  # batch 1, one call per frame
    assert reader.people == 2
    snap = ledger.snapshot()
    assert snap["cams"]["cam01"]["processed"] == 3
    assert snap["stages"]["mean_batch"] == 1.0
