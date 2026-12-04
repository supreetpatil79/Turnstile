"""Turn the MOT17 train sequences into camera-like H.264 files and one-camera site files for DeepStream.

    python scripts/mot17_prepare.py --mot ~/datasets/mot17det/train --media media/mot17 --sites results/mot17/sites

Each sequence is encoded at its own frame rate and size (MOT17-05 is 640x480 at 14 fps), with a 2 s GOP and
no B-frames, as a camera would send it. Frame n of the file is MOT17 frame n, so boxes logged by PTS line up
with the ground truth.

Two sites per sequence: <seq>.yaml has no empty-scene calibration, so `--policy activity` fails open and
runs like `all`; <seq>-cal.yaml sets empty_bytes to the 5th percentile of the sequence's own P-frame sizes.
MOT17 has no empty footage to calibrate from, and every scene is busy, so this proxy sits above a true
empty level: the scheduler goes idle more readily than it would with a real calibration. For accuracy that
is the pessimistic side.
"""

from __future__ import annotations

import argparse
import configparser
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml


def seqinfo(seq_dir: Path) -> dict:
    c = configparser.ConfigParser()
    c.read(seq_dir / "seqinfo.ini")
    s = c["Sequence"]
    return {"fps": int(s["frameRate"]), "length": int(s["seqLength"]), "w": int(s["imWidth"]), "h": int(s["imHeight"])}


def encode(seq_dir: Path, info: dict, out: Path) -> None:
    gop = 2 * info["fps"]
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(info["fps"]),
            "-i",
            str(seq_dir / "img1" / "%06d.jpg"),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-g",
            str(gop),
            "-keyint_min",
            str(gop),
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )


def packets(path: Path) -> tuple[list[int], list[bool]]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=size,flags",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    pk = json.loads(out)["packets"]
    return [int(p["size"]) for p in pk], ["K" in p["flags"] for p in pk]


def site(seq: str, info: dict, url: str, empty_bytes: float | None) -> dict:
    cam: dict = {"id": seq, "url": url, "image_size": [info["w"], info["h"]]}
    if empty_bytes is not None:
        cam["empty_bytes"] = round(empty_bytes, 1)
    # no floor geometry: boxes and tracks only; TrackHub still wants a door list and a queue polygon
    return {
        "site": seq,
        "fps": info["fps"],
        "report_minutes": 15,
        "cameras": [cam],
        "doors": [],
        "queue": {"polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mot", type=Path, required=True, help="MOT17 train directory (one folder per sequence)")
    ap.add_argument("--media", type=Path, default=Path("media/mot17"))
    ap.add_argument("--sites", type=Path, default=Path("results/mot17/sites"))
    ap.add_argument("--container-media", default="/media/mot17", help="where the media directory is mounted")
    args = ap.parse_args()
    args.media.mkdir(parents=True, exist_ok=True)
    args.sites.mkdir(parents=True, exist_ok=True)
    for seq_dir in sorted(p for p in args.mot.iterdir() if (p / "seqinfo.ini").exists()):
        seq, info = seq_dir.name, seqinfo(seq_dir)
        mp4 = args.media / f"{seq}.mp4"
        if not mp4.exists():
            encode(seq_dir, info, mp4)
        sizes, keys = packets(mp4)
        assert len(sizes) == info["length"], f"{seq}: {len(sizes)} packets for {info['length']} frames"
        p_sizes = [s for s, k in zip(sizes, keys, strict=True) if not k]
        empty = float(np.percentile(p_sizes, 5))
        url = f"file://{args.container_media}/{seq}.mp4"
        for suffix, eb in (("", None), ("-cal", empty)):
            (args.sites / f"{seq}{suffix}.yaml").write_text(yaml.safe_dump(site(seq, info, url, eb), sort_keys=False))
        print(
            f"{seq}: {info['w']}x{info['h']} @ {info['fps']} fps, {info['length']} frames, "
            f"P-frame bytes p5 {empty:.0f} / median {np.median(p_sizes):.0f}"
        )


if __name__ == "__main__":
    main()
