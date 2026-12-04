"""Fault-injecting RTSP relay.

Sits between the pipeline and the recorder (RTSP over TCP, so all media rides one
connection per camera) and breaks the link on a schedule:

    down       close the camera's connections and refuse new ones (link cut, NVR reboot)
    stall      stop forwarding bytes but keep the socket open (frozen link)
    bandwidth  cap throughput to `mbps` (congested uplink)
    latency    add `ms` of delay per chunk (slow relay hop)

Schedule file (JSON), times in seconds from relay start; "cams" is a list or "*":

    [{"at": 20, "for": 10, "fault": "down", "cams": ["cam03"]},
     {"at": 40, "for": 20, "fault": "bandwidth", "mbps": 1.5, "cams": "*"}]

Every fault start/end is logged as a JSON line, so a run's frame losses can be lined up
against what was done to the network.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path

log = logging.getLogger("turnstile.relay")

PATH_RE = re.compile(rb"rtsp://[^/\s]+/([^\s/?]+)")


class Relay:
    def __init__(
        self,
        listen_port: int,
        upstream: tuple[str, int],
        schedule: list[dict],
        events_path: Path | None = None,
        bind: str = "127.0.0.1",
    ):
        """`bind`: 0.0.0.0 when the pipeline is not on this host's loopback (a container, another box)."""
        self.listen_port = listen_port
        self.bind = bind
        self.upstream = upstream
        self.schedule = schedule
        self.events_path = events_path
        self.active: dict[str, dict[str, dict]] = defaultdict(dict)  # cam|"*" -> fault -> params
        self.conns: dict[str, set[asyncio.StreamWriter]] = defaultdict(set)
        self.t0 = time.monotonic()

    # --- fault state -------------------------------------------------------

    def _faults(self, cam: str) -> dict[str, dict]:
        return {**self.active.get("*", {}), **self.active.get(cam, {})}

    def _event(self, kind: str, spec: dict) -> None:
        rec = {"t": round(time.monotonic() - self.t0, 3), "wall": round(time.time(), 3), "event": kind, **spec}
        log.info("%s", json.dumps(rec))
        if self.events_path:
            with self.events_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    async def _run_schedule(self) -> None:
        async def one(spec: dict) -> None:
            await asyncio.sleep(spec["at"])
            targets = ["*"] if spec.get("cams", "*") == "*" else list(spec["cams"])
            params = {k: v for k, v in spec.items() if k not in ("at", "for", "fault", "cams")}
            for cam in targets:
                self.active[cam][spec["fault"]] = params
            self._event("fault_start", spec)
            if spec["fault"] == "down":
                for cam in list(self.conns) if targets == ["*"] else targets:
                    for w in list(self.conns.get(cam, ())):
                        w.close()
            await asyncio.sleep(spec["for"])
            for cam in targets:
                self.active[cam].pop(spec["fault"], None)
            self._event("fault_end", spec)

        await asyncio.gather(*(one(s) for s in self.schedule))

    # --- data path ---------------------------------------------------------

    async def _shape(self, cam: str, nbytes: int) -> None:
        while "stall" in self._faults(cam):
            await asyncio.sleep(0.05)
        f = self._faults(cam)
        if "latency" in f:
            await asyncio.sleep(f["latency"].get("ms", 100) / 1000)
        if "bandwidth" in f:
            await asyncio.sleep(nbytes * 8 / (f["bandwidth"].get("mbps", 1.0) * 1e6))

    async def _pump(self, cam: str, r: asyncio.StreamReader, w: asyncio.StreamWriter, shaped: bool) -> None:
        try:
            while chunk := await r.read(64 * 1024):
                if shaped:
                    await self._shape(cam, len(chunk))
                w.write(chunk)
                await w.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            w.close()

    async def _handle(self, cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        first = await cr.read(4096)
        m = PATH_RE.search(first)
        # camNN_sub is the same physical camera as camNN: it shares that camera's link
        cam = m.group(1).decode().split("_")[0] if m else "?"
        if "down" in self._faults(cam):
            cw.close()
            return
        try:
            ur, uw = await asyncio.open_connection(*self.upstream)
        except OSError:
            cw.close()
            return
        uw.write(first)
        self.conns[cam].update((cw, uw))
        try:
            # shape the recorder->client direction: that is where the video flows
            await asyncio.gather(self._pump(cam, cr, uw, shaped=False), self._pump(cam, ur, cw, shaped=True))
        finally:
            self.conns[cam].difference_update((cw, uw))

    async def serve(self) -> None:
        server = await asyncio.start_server(self._handle, self.bind, self.listen_port)
        self.t0 = time.monotonic()
        log.info(
            "relay %s:%d -> %s:%d, %d scheduled faults", self.bind, self.listen_port, *self.upstream, len(self.schedule)
        )
        async with server:
            await asyncio.gather(server.serve_forever(), self._run_schedule())


def load_schedule(path: Path | None) -> list[dict]:
    return json.loads(path.read_text()) if path else []
