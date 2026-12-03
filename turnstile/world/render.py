"""Render the synthetic building through each camera and encode it like a recorder would.

Each camera sees a textured floor (1 m tiles) through its real projection, with walls
beyond the building edge, and every visitor in view drawn as a body and head at the
right size and depth order, coloured by their appearance vector. Frames get mild sensor
noise and are encoded as VBR H.264 (CRF, 2 s GOP, no B-frames), the way NVRs encode
substreams, so compressed frame size responds to motion as it does on real cameras.

Output per camera: an .mp4 and the true per-frame list of visible people.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from .geometry import Camera
from .layout import Layout
from .sensors import PERSON_HEIGHT_M

W, H = 640, 360


def background(cam: Camera, layout: Layout, rng: np.random.Generator) -> np.ndarray:
    scale = W / cam.width
    u, v = np.meshgrid((np.arange(W) + 0.5) / scale, (np.arange(H) + 0.5) / scale)
    pix = np.column_stack([u.ravel(), v.ravel()])
    h = np.column_stack([pix, np.ones(len(pix))]) @ cam.H_inv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = h[:, :2] / h[:, 2:3]
    # rays that never hit the floor in front of the camera (horizon and above) look at the wall
    ray = np.column_stack([pix, np.ones(len(pix))]) @ np.linalg.inv(cam.K).T @ cam.R
    floor = (
        (ray[:, 2] < -1e-6)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] <= layout.width)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] <= layout.depth)
    )
    img = np.empty((len(pix), 3), dtype=np.float32)
    tile = (np.floor(xy[:, 0]) + np.floor(xy[:, 1])) % 2
    img[:] = np.array([150, 148, 140]) + tile[:, None] * np.array([28, 26, 22])
    img[~floor] = np.array([95, 100, 110])
    img += rng.normal(0, 6, img.shape)  # fixed texture, not temporal noise
    return np.clip(img, 0, 255).reshape(H, W, 3).astype(np.uint8)


def draw_people(frame: np.ndarray, cam: Camera, xy: np.ndarray, colors: np.ndarray) -> list[int]:
    """Draw visible people far-to-near; return indices drawn."""
    if len(xy) == 0:
        return []
    n = len(xy)
    foot, z = cam.project(np.column_stack([xy, np.zeros(n)]))
    head, _ = cam.project(np.column_stack([xy, np.full(n, PERSON_HEIGHT_M)]))
    vis = np.flatnonzero(cam.sees_floor(xy))
    s = W / cam.width
    drawn = []
    for i in vis[np.argsort(-z[vis])]:
        fx, fy, hy = foot[i, 0] * s, foot[i, 1] * s, head[i, 1] * s
        hgt = fy - hy
        if hgt < 6:
            continue
        w = 0.36 * hgt
        x0, x1 = int(max(0, fx - w / 2)), int(min(W, fx + w / 2))
        head_h = 0.16 * hgt
        y_head, y_body, y_end = int(max(0, hy)), int(max(0, hy + head_h)), int(min(H, fy))
        if x1 <= x0 or y_end <= y_body:
            continue
        frame[y_body:y_end, x0:x1] = colors[i]
        hx0, hx1 = int(max(0, fx - w * 0.28)), int(min(W, fx + w * 0.28))
        frame[y_head:y_body, hx0:hx1] = (205, 170, 140)
        drawn.append(int(i))
    return drawn


def appearance_rgb(app: np.ndarray) -> np.ndarray:
    return np.clip(128 + 90 * app[:, :3] / (np.abs(app[:, :3]).max(axis=1, keepdims=True) + 1e-9), 20, 235).astype(
        np.uint8
    )


class CameraEncoder:
    def __init__(self, path: Path, fps: int, crf: int = 28, gop: int = 50):
        self.out = av.open(str(path), mode="w")
        self.stream = self.out.add_stream("libx264", rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = W, H, "yuv420p"
        self.stream.options = {
            "crf": str(crf),
            "preset": "veryfast",
            "g": str(gop),
            "keyint_min": str(gop),
            "sc_threshold": "0",
            "bf": "0",
        }
        self.stream.time_base = Fraction(1, fps)
        self.sizes: list[int] = []
        self.keys: list[bool] = []
        self.n = 0

    def write(self, rgb: np.ndarray) -> None:
        f = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        f.pts = self.n
        self.n += 1
        self._mux(self.stream.encode(f))

    def _mux(self, packets) -> None:
        for p in packets:
            self.sizes.append(p.size)
            self.keys.append(bool(p.is_keyframe))
            self.out.mux(p)

    def close(self) -> None:
        self._mux(self.stream.encode(None))
        self.out.close()


def render_camera(
    cam: Camera,
    layout: Layout,
    xy_frames: list,
    id_frames: list,
    colors_by_id: dict,
    out_path: Path,
    fps: int,
    seed: int,
    noise: float,
    calib_frames: int = 0,
) -> dict:
    """Render one camera from recorded positions. Runs in its own process.

    `calib_frames` empty-scene frames come first (the building before opening); their packet
    sizes are returned separately and the clip itself starts after them.
    """
    rng = np.random.default_rng(seed)
    bg = background(cam, layout, rng)
    calib = CameraEncoder(Path(str(out_path).replace(".mp4", "_empty.mp4")), fps)
    for _ in range(calib_frames):
        img = np.clip(bg.astype(np.int16) + rng.normal(0, noise, bg.shape).astype(np.int16), 0, 255).astype(np.uint8)
        calib.write(img)
    calib.close()
    enc = CameraEncoder(out_path, fps)
    visible: list[list[int]] = []
    for xy, ids in zip(xy_frames, id_frames, strict=True):
        img = bg.copy()
        colors = np.array([colors_by_id[i] for i in ids], dtype=np.uint8).reshape(-1, 3)
        drawn = draw_people(img, cam, xy, colors)
        visible.append([int(ids[i]) for i in drawn])
        if noise:
            img = np.clip(img.astype(np.int16) + rng.normal(0, noise, img.shape).astype(np.int16), 0, 255).astype(
                np.uint8
            )
        enc.write(img)
    enc.close()
    return {
        "cam": cam.name,
        "sizes": enc.sizes,
        "keys": enc.keys,
        "visible": visible,
        "empty_sizes": calib.sizes,
        "empty_keys": calib.keys,
    }


def render_cameras(
    layout: Layout,
    xy_frames: list,
    id_frames: list,
    appearance_by_id: dict,
    out_dir: Path,
    fps: int,
    seed: int = 0,
    noise: float = 3.0,
    workers: int | None = None,
    calib_frames: int = 125,
) -> dict:
    """Render every camera in parallel. Writes camNN.mp4, truth.json and packets.json to out_dir."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    ids_all = sorted(appearance_by_id)
    rgb = appearance_rgb(np.array([appearance_by_id[i] for i in ids_all])) if ids_all else np.zeros((0, 3), np.uint8)
    colors_by_id = {i: tuple(int(c) for c in rgb[k]) for k, i in enumerate(ids_all)}
    with ProcessPoolExecutor(max_workers=workers or len(layout.cameras), mp_context=mp.get_context("spawn")) as ex:
        futs = [
            ex.submit(
                render_camera,
                cam,
                layout,
                xy_frames,
                id_frames,
                colors_by_id,
                out_dir / f"{cam.name}.mp4",
                fps,
                seed + k,
                noise,
                calib_frames,
            )
            for k, cam in enumerate(layout.cameras)
        ]
        res = [f.result() for f in futs]
    packets = {
        r["cam"]: {
            "sizes": r["sizes"],
            "keys": r["keys"],
            "empty_sizes": r["empty_sizes"],
            "empty_keys": r["empty_keys"],
        }
        for r in res
    }
    truth = {r["cam"]: r["visible"] for r in res}
    (out_dir / "truth.json").write_text(json.dumps({"fps": fps, "visible": truth}))
    (out_dir / "packets.json").write_text(json.dumps(packets))
    return {"truth": truth, "packets": packets}
