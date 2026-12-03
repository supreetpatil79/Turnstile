"""Camera clips with a CCTV-like encoding: H.264, 2 s GOP, no B-frames, CBR.

Main stream 1080p25 at 3 Mbit/s (recording); substream 640x360 at 512 kbit/s (analytics).
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def cctv_encode(bitrate: str = "3M") -> list[str]:
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-profile:v",
        "main",
        "-g",
        "50",
        "-keyint_min",
        "50",
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-b:v",
        bitrate,
        "-maxrate",
        bitrate,
        "-bufsize",
        bitrate,
        "-pix_fmt",
        "yuv420p",
        "-an",
    ]


MAIN = ("1920x1080", "3M")
SUB = ("640x360", "512k")


def synthetic(out: Path, seconds: int = 30, size: str = MAIN[0], fps: int = 25, bitrate: str = MAIN[1]) -> Path:
    """Moving test pattern with temporal noise, so the encoder spends real bits like a camera does."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={size}:rate={fps}",
            "-vf",
            "noise=alls=12:allf=t+u",
            "-t",
            str(seconds),
            *cctv_encode(bitrate),
            str(out),
        ],
        check=True,
    )
    return out


def from_video(
    src: Path, out: Path, seconds: int | None = None, size: str = MAIN[0], fps: int = 25, bitrate: str = MAIN[1]
) -> Path:
    """Re-encode real footage (e.g. a WILDTRACK camera) to the same CCTV profile."""
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = size.split("x")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-vf", f"scale={w}:{h},fps={fps}", *cctv_encode(bitrate), str(out)]
    subprocess.run(cmd, check=True)
    return out
