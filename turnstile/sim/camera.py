"""One emulated IP camera: loop a clip into an RTSP server at exactly its frame rate, forever.

`ffmpeg -re -stream_loop -1 -c copy` drifts (26-28 fps for a 25 fps clip, a burst at each
loop), which corrupts any lag measurement downstream. Here packets are loaded once,
timestamps are rewritten to be strictly continuous, and each frame is sent on an
absolute schedule (t0 + n / fps), so a camera never runs fast or slow over a 72 h run.

Run as its own process so killing it looks like a camera dying:

    python -m turnstile.sim.camera --clip media/x.mp4 --url rtsp://127.0.0.1:8554/cam01 \
        --clip media/x_sub.mp4 --url rtsp://127.0.0.1:8554/cam01_sub
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import signal
import sys
import time
from fractions import Fraction

import av

log = logging.getLogger(__name__)


def load(clip: str):
    with av.open(clip) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or s.guessed_rate or 25)
        packets = [(bytes(p), p.is_keyframe) for p in c.demux(s) if p.size]
    return fps, packets


def publish(outputs: list[tuple[str, str]], start_frame: int = 0) -> None:
    """Publish one or more (clip, url) streams in lockstep, like a camera's main + substream."""
    streams = []
    for clip, url in outputs:
        fps, packets = load(clip)
        with av.open(clip) as src:
            out = av.open(url, mode="w", format="rtsp", options={"rtsp_transport": "tcp"})
            ostream = out.add_stream_from_template(src.streams.video[0])
            out.start_encoding()
        keyframes = [i for i, (_, k) in enumerate(packets) if k]
        first = max((k for k in keyframes if k <= start_frame % len(packets)), default=0)
        streams.append({"fps": fps, "packets": packets, "out": out, "stream": ostream, "i": first, "url": url})
    fps = streams[0]["fps"]
    tb = Fraction(1, 90000)
    ticks = round(90000 / fps)

    running = True

    def _stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    t0 = time.monotonic()
    n = 0
    try:
        while running:
            wait = t0 + n / fps - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            for st in streams:
                data, key = st["packets"][st["i"]]
                pkt = av.Packet(data)
                pkt.stream = st["stream"]
                pkt.time_base = tb
                pkt.pts = pkt.dts = n * ticks
                pkt.duration = ticks
                pkt.is_keyframe = key
                st["out"].mux(pkt)
                st["i"] = (st["i"] + 1) % len(st["packets"])
            n += 1
    except (BrokenPipeError, av.error.FFmpegError) as e:
        log.error("camera %s: %s", streams[0]["url"], e)
        sys.exit(1)
    finally:
        for st in streams:
            with contextlib.suppress(Exception):
                st["out"].close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="append", required=True, help="repeat with --url for a substream")
    ap.add_argument("--url", action="append", required=True)
    ap.add_argument("--start-frame", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s camera %(message)s")
    if len(a.clip) != len(a.url):
        ap.error("--clip and --url must pair up")
    publish(list(zip(a.clip, a.url, strict=True)), a.start_frame)


if __name__ == "__main__":
    main()
