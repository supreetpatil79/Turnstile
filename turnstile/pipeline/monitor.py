"""Live view of the ledger: Prometheus metrics, a JSON API, and a one-page dashboard.

    GET /             dashboard (where every frame went, per camera, over time)
    GET /metrics      Prometheus text format
    GET /api/state    latest snapshot + per-second history + fault events

Runs inside the pipeline process on a daemon thread; nothing leaves the machine.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

from .ledger import OUTCOMES

log = logging.getLogger("turnstile.monitor")
PAGE = Path(__file__).with_name("dashboard.html")


class Monitor:
    def __init__(self, pipeline, port: int = 8088, events_path: Path | None = None, history_s: int = 900):
        self.pipe = pipeline
        self.events_path = events_path
        self.history: deque = deque(maxlen=history_s)
        self.latest: dict = {}
        self.t_start = time.time()
        self._prev: dict | None = None
        self._lock = threading.Lock()
        self._proc = psutil.Process()
        self._proc.cpu_percent(None)
        threading.Thread(target=self._sample_loop, name="monitor-sampler", daemon=True).start()
        handler = _handler(self)
        self.server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        threading.Thread(target=self.server.serve_forever, name="monitor-http", daemon=True).start()
        log.info("dashboard on http://127.0.0.1:%d", port)

    def _sample_loop(self) -> None:
        while not self.pipe.stop.is_set():
            time.sleep(1.0)
            snap = self.pipe.ledger.snapshot()
            now = time.time()
            rates = {}
            if self._prev:
                for cam, row in snap["cams"].items():
                    prev = self._prev["cams"].get(cam, {})
                    rates[cam] = {k: max(0, row[k] - prev.get(k, 0)) for k in OUTCOMES}
            sample = {
                "t": round(now, 3),
                "rates": rates,
                "lag": {c: r["lag_s"] for c, r in snap["cams"].items()},
                "p99_ms": snap["totals"]["p99_ms"],
                "queue": self.pipe.queue_depth(),
                "cpu": self._proc.cpu_percent(None),
                "rss_mb": round(self._proc.memory_info().rss / 2**20, 1),
            }
            with self._lock:
                self._prev = snap
                self.latest = snap
                self.history.append(sample)

    def state(self) -> dict:
        with self._lock:
            return {
                "latest": self.latest,
                "history": list(self.history),
                "events": self._events(),
                "started": self.t_start,
            }

    def _events(self) -> list[dict]:
        if not self.events_path or not self.events_path.exists():
            return []
        out = []
        for line in self.events_path.read_text().splitlines()[-200:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def metrics(self) -> str:
        with self._lock:
            snap, hist = self.latest, (self.history[-1] if self.history else {})
        if not snap:
            return ""
        lines = [
            "# HELP turnstile_frames_total Frames by camera and final outcome.",
            "# TYPE turnstile_frames_total counter",
        ]
        for cam, row in snap["cams"].items():
            for k in OUTCOMES:
                lines.append(f'turnstile_frames_total{{cam="{cam}",outcome="{k}"}} {row[k]}')
        lines += [
            "# HELP turnstile_lag_seconds How far decode trails the camera's live edge.",
            "# TYPE turnstile_lag_seconds gauge",
        ]
        lines += [f'turnstile_lag_seconds{{cam="{c}"}} {r["lag_s"]}' for c, r in snap["cams"].items()]
        lines += ["# HELP turnstile_reconnects_total Camera reconnects.", "# TYPE turnstile_reconnects_total counter"]
        lines += [f'turnstile_reconnects_total{{cam="{c}"}} {r["reconnects"]}' for c, r in snap["cams"].items()]
        t = snap["totals"]
        for name, val, help_ in (
            ("turnstile_latency_p99_ms", t["p99_ms"], "Capture-to-processed latency, p99."),
            ("turnstile_latency_p50_ms", t["p50_ms"], "Capture-to-processed latency, p50."),
            ("turnstile_queue_depth", hist.get("queue", 0), "Frames waiting for inference."),
            ("turnstile_rss_megabytes", hist.get("rss_mb", 0), "Pipeline process memory."),
        ):
            lines += [f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {0 if val is None else val}"]
        return "\n".join(lines) + "\n"


def _handler(mon: Monitor):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/metrics":
                self._send(200, mon.metrics().encode(), "text/plain; version=0.0.4")
            elif self.path == "/api/state":
                self._send(200, json.dumps(mon.state()).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    return H
