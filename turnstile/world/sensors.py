"""Turn true positions into per-camera detections with the failure modes a real detector has.

- people only appear where the camera sees their feet, within range
- nearer people occlude farther ones
- misses grow with distance; box edges jitter in proportion to box size, so the floor
  position recovered from the foot point gets worse with distance (as it does for real)
- a few false positives per camera per minute
- each detection carries an appearance embedding (a stand-in for a ReID model): the
  person's true vector plus noise and a per-camera colour shift

`gt_id` rides along for scoring only; the analytics never read it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crowd import APPEARANCE_DIM
from .geometry import Camera

PERSON_HEIGHT_M = 1.7


@dataclass(slots=True)
class Detection:
    cam: str
    bbox: np.ndarray  # x1, y1, x2, y2 pixels
    score: float
    emb: np.ndarray
    gt_id: int = -1

    @property
    def foot(self) -> np.ndarray:
        return np.array([(self.bbox[0] + self.bbox[2]) / 2, self.bbox[3]])


@dataclass
class SensorParams:
    miss_base: float = 0.04
    miss_far: float = 0.10  # extra miss probability at max range
    occlusion_frac: float = 0.55  # share of a box covered before it counts as occluded
    p_miss_occluded: float = 0.75
    jitter: float = 0.025  # box edge noise, fraction of box height
    fp_per_min: float = 1.5
    reid_noise: float = 0.18  # per-dimension embedding noise (0 = perfect ReID)
    cam_shift: float = 0.08


class Sensors:
    def __init__(self, cameras: list[Camera], params: SensorParams, rng: np.random.Generator):
        self.cameras, self.p, self.rng = cameras, params, rng
        self.shift = {c.name: rng.normal(0, params.cam_shift, APPEARANCE_DIM) for c in cameras}

    def observe(self, xy: np.ndarray, ids: np.ndarray, appearance: np.ndarray, dt: float) -> dict[str, list[Detection]]:
        return {cam.name: self.observe_camera(cam, xy, ids, appearance, dt) for cam in self.cameras}

    def observe_camera(
        self, cam: Camera, xy: np.ndarray, ids: np.ndarray, appearance: np.ndarray, dt: float
    ) -> list[Detection]:
        """One inference on one camera; `dt` scales the false-positive rate."""
        return self._camera(cam, xy, ids, appearance) + self._false_positives(cam, dt)

    def _camera(self, cam: Camera, xy, ids, appearance) -> list[Detection]:
        if len(xy) == 0:
            return []
        n = len(xy)
        foot_px, z = cam.project(np.column_stack([xy, np.zeros(n)]))
        head_px, _ = cam.project(np.column_stack([xy, np.full(n, PERSON_HEIGHT_M)]))
        vis = cam.sees_floor(xy)
        if not vis.any():
            return []
        idx = np.flatnonzero(vis)
        idx = idx[np.argsort(z[idx])]  # nearest first, for occlusion
        p = self.p
        dets: list[Detection] = []
        placed: list[np.ndarray] = []
        for i in idx:
            h = foot_px[i, 1] - max(head_px[i, 1], -1e4)
            if h < 12:
                continue
            w = 0.42 * h
            box = np.array([foot_px[i, 0] - w / 2, max(0.0, head_px[i, 1]), foot_px[i, 0] + w / 2, foot_px[i, 1]])
            covered = max((_cover(box, b) for b in placed), default=0.0)
            placed.append(box)
            dist = float(np.linalg.norm(xy[i] - cam.position))
            p_miss = p.miss_base + p.miss_far * (dist / cam.max_range_m) ** 2
            if covered > p.occlusion_frac:
                p_miss = max(p_miss, p.p_miss_occluded)
            if self.rng.random() < p_miss:
                continue
            box = box + self.rng.normal(0, p.jitter * h, 4)
            dets.append(
                Detection(
                    cam.name, box, float(self.rng.uniform(0.5, 0.95)), self._embed(cam, appearance[i]), int(ids[i])
                )
            )
        return dets

    def _embed(self, cam: Camera, true_vec: np.ndarray) -> np.ndarray:
        e = true_vec + self.shift[cam.name] + self.rng.normal(0, self.p.reid_noise, APPEARANCE_DIM)
        return e / np.linalg.norm(e)

    def _false_positives(self, cam: Camera, dt: float) -> list[Detection]:
        out = []
        for _ in range(self.rng.poisson(self.p.fp_per_min / 60 * dt)):
            # a person-sized box somewhere on the visible floor
            for _try in range(10):
                pt = cam.position + self.rng.uniform(-cam.max_range_m, cam.max_range_m, 2)
                if cam.sees_floor(pt[None])[0]:
                    break
            else:
                continue
            foot, _ = cam.project(np.array([[*pt, 0.0]]))
            head, _ = cam.project(np.array([[*pt, PERSON_HEIGHT_M]]))
            h = foot[0, 1] - head[0, 1]
            w = 0.42 * h
            box = np.array([foot[0, 0] - w / 2, head[0, 1], foot[0, 0] + w / 2, foot[0, 1]])
            e = self.rng.normal(size=APPEARANCE_DIM)
            out.append(Detection(cam.name, box, float(self.rng.uniform(0.3, 0.6)), e / np.linalg.norm(e), -1))
        return out


def _cover(box: np.ndarray, other: np.ndarray) -> float:
    """Fraction of `box` covered by `other`."""
    ix = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    iy = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return ix * iy / area if area > 0 else 0.0
