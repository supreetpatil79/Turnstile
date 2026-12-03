"""A simulated building: one MediaMTX "recorder" and N cameras replaying clips over RTSP in real time."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

log = logging.getLogger("turnstile.building")

CONFIG = Path(__file__).with_name("mediamtx.yml")


class Building:
    def __init__(
        self,
        clips: list[Path],
        cams: int,
        rtsp_port: int = 8554,
        api: str = "http://127.0.0.1:9997",
        sub_clips: list[Path] | None = None,
    ):
        """`sub_clips` (same length/GOP as `clips`) adds a camNN_sub substream per camera."""
        if not clips:
            raise ValueError("need at least one clip")
        self.clips = clips
        self.sub_clips = sub_clips
        self.cams = cams
        self.rtsp_port = rtsp_port
        self.api = api
        self._server: subprocess.Popen | None = None
        self._config_path: Path | None = None
        self._publishers: list[subprocess.Popen] = []

    @staticmethod
    def cam_name(i: int) -> str:
        return f"cam{i + 1:02d}"

    def urls(self, host: str = "127.0.0.1", port: int | None = None, stream: str = "main") -> dict[str, str]:
        port = port or self.rtsp_port
        suffix = "_sub" if stream == "sub" else ""
        return {self.cam_name(i): f"rtsp://{host}:{port}/{self.cam_name(i)}{suffix}" for i in range(self.cams)}

    def _paths(self) -> set[str]:
        names = set(self.urls())
        if self.sub_clips:
            names |= {f"{n}_sub" for n in names}
        return names

    def start(self, ready_timeout_s: float | None = None) -> Building:
        try:
            return self._start(ready_timeout_s or max(20.0, 0.6 * self.cams))
        except BaseException:
            self.stop()  # never leave orphaned cameras or a recorder behind
            raise

    def _start(self, ready_timeout_s: float) -> Building:
        if not self._api_up():
            if not shutil.which("mediamtx"):
                raise RuntimeError("mediamtx not found; brew install mediamtx")
            self._server = subprocess.Popen(["mediamtx", str(self._write_config())])
            self._wait(self._api_up, 10.0, "mediamtx API")

        for i in range(self.cams):
            self._publishers.append(subprocess.Popen(self._camera_cmd(i)))

        self._wait(
            lambda: self.ready_count() >= len(self._paths()), ready_timeout_s, f"{len(self._paths())} camera streams"
        )
        log.info("building up: %d cameras on rtsp://127.0.0.1:%d/camNN", self.cams, self.rtsp_port)
        return self

    def _write_config(self) -> Path:
        """The recorder's config for this building's ports (the template hard-codes the defaults)."""
        api_host_port = urlsplit(self.api).netloc
        text = CONFIG.read_text()
        text = text.replace("rtspAddress: :8554", f"rtspAddress: :{self.rtsp_port}")
        text = text.replace("apiAddress: 127.0.0.1:9997", f"apiAddress: {api_host_port}")
        fd, name = tempfile.mkstemp(prefix="mediamtx-", suffix=".yml")
        with os.fdopen(fd, "w") as f:
            f.write(text)
        self._config_path = Path(name)
        return self._config_path

    def _camera_cmd(self, i: int) -> list[str]:
        clip = self.clips[i % len(self.clips)]
        # stagger start points so cameras don't hit keyframes in lockstep
        cmd = [
            sys.executable,
            "-m",
            "turnstile.sim.camera",
            "--clip",
            str(clip),
            "--url",
            f"rtsp://127.0.0.1:{self.rtsp_port}/{self.cam_name(i)}",
            "--start-frame",
            str(i * 37),
        ]
        if self.sub_clips:
            cmd += [
                "--clip",
                str(self.sub_clips[i % len(self.sub_clips)]),
                "--url",
                f"rtsp://127.0.0.1:{self.rtsp_port}/{self.cam_name(i)}_sub",
            ]
        return cmd

    def kill_camera(self, i: int) -> None:
        """Camera loses power: its process dies and its streams vanish from the recorder."""
        p = self._publishers[i]
        p.kill()
        p.wait()

    def restart_camera(self, i: int) -> None:
        if self._publishers[i].poll() is None:
            return
        self._publishers[i] = subprocess.Popen(self._camera_cmd(i))

    def publisher_pids(self) -> list[int]:
        return [p.pid for p in self._publishers]

    def stop(self) -> None:
        for p in self._publishers:
            p.terminate()
        for p in self._publishers:
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        self._publishers.clear()
        if self._server:
            self._server.terminate()
            self._server.wait(5)
            self._server = None
        if self._config_path:
            self._config_path.unlink(missing_ok=True)
            self._config_path = None

    def __enter__(self) -> Building:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def ready_count(self) -> int:
        try:
            with urllib.request.urlopen(f"{self.api}/v3/paths/list?itemsPerPage=10000", timeout=1) as r:
                items = json.load(r).get("items", [])
        except OSError:
            return 0
        names = self._paths()
        return sum(1 for it in items if it.get("name") in names and it.get("ready"))

    def _api_up(self) -> bool:
        try:
            urllib.request.urlopen(f"{self.api}/v3/paths/list", timeout=1).close()
            return True
        except OSError:
            return False

    @staticmethod
    def _wait(cond, timeout: float, what: str) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return
            time.sleep(0.2)
        raise TimeoutError(f"timed out waiting for {what}")
