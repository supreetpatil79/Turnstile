"""Per-camera tracking on the floor plane.

Detections are mapped to metres through the camera's floor homography (foot point =
bottom-centre of the box) and tracked there with a constant-velocity Kalman filter and
Hungarian assignment. Tracking in metres rather than pixels means one gate (in metres)
works at every distance, and the output is already in the coordinates the cross-camera
merge needs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..world.geometry import Camera


@dataclass
class TrackerParams:
    gate_m: float = 1.3
    confirm_hits: int = 3
    max_misses: int = 5  # ticks a confirmed track coasts before it is dropped
    accel_noise: float = 1.5  # m/s^2
    meas_noise_m: float = 0.25  # at 5 m; scales with distance
    emb_momentum: float = 0.85


@dataclass
class LocalTrack:
    cam: str
    id: int
    x: np.ndarray  # [x, y, vx, vy]
    P: np.ndarray
    emb: np.ndarray
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    gt: Counter = field(default_factory=Counter)  # scoring only

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2]

    @property
    def vel(self) -> np.ndarray:
        return self.x[2:]


class CameraTracker:
    def __init__(self, cam: Camera, dt: float, params: TrackerParams | None = None):
        self.cam, self.dt, self.p = cam, dt, params or TrackerParams()
        self.tracks: list[LocalTrack] = []
        self._next = 0
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        q = self.p.accel_noise**2
        g = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.Q = g @ g.T * q
        self.H = np.eye(2, 4)
        self.confirmed_total = 0  # what a camera-by-camera count would report

    def _meas_R(self, z: np.ndarray) -> np.ndarray:
        d = max(1.0, float(np.linalg.norm(z - self.cam.position)))
        s = self.p.meas_noise_m * d / 5
        return np.eye(2) * s * s

    def step(self, detections: list | None) -> list[LocalTrack]:
        """Advance one tick; return confirmed tracks updated this tick.

        `detections=None` means the detector did not run on this camera this tick (it was
        scheduled off): tracks are predicted forward but not penalised for missing.
        """
        for t in self.tracks:
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q
        if detections is None:
            return []

        if detections:
            feet = np.array([d.foot for d in detections])
            z = self.cam.image_to_floor(feet)
        else:
            z = np.zeros((0, 2))

        matched_t, matched_d = set(), set()
        if self.tracks and len(z):
            pred = np.array([t.pos for t in self.tracks])
            cost = np.linalg.norm(pred[:, None, :] - z[None, :, :], axis=2)
            big = 1e6
            cost_g = np.where(cost <= self.p.gate_m, cost, big)
            rows, cols = linear_sum_assignment(cost_g)
            for r, c in zip(rows, cols, strict=True):
                if cost_g[r, c] >= big:
                    continue
                self._update(self.tracks[r], z[c], detections[c])
                matched_t.add(r)
                matched_d.add(c)

        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.misses += 1

        for c in range(len(z)):
            if c not in matched_d:
                d = detections[c]
                P = np.diag([0.3, 0.3, 1.0, 1.0])
                t = LocalTrack(self.cam.name, self._next, np.array([*z[c], 0.0, 0.0]), P, d.emb.copy())
                t.gt[d.gt_id] += 1
                self._next += 1
                self.tracks.append(t)

        self.tracks = [t for t in self.tracks if (t.misses <= self.p.max_misses if t.confirmed else t.misses == 0)]
        return [t for t in self.tracks if t.confirmed and t.misses == 0]

    def _update(self, t: LocalTrack, z: np.ndarray, det) -> None:
        R = self._meas_R(z)
        S = self.H @ t.P @ self.H.T + R
        K = t.P @ self.H.T @ np.linalg.inv(S)
        t.x = t.x + K @ (z - self.H @ t.x)
        t.P = (np.eye(4) - K @ self.H) @ t.P
        t.hits += 1
        t.misses = 0
        # plain running mean while the track is young (every sample counts equally), EMA after
        w = max(1.0 - self.p.emb_momentum, 1.0 / t.hits)
        e = (1 - w) * t.emb + w * det.emb
        t.emb = e / np.linalg.norm(e)
        t.gt[det.gt_id] += 1
        if not t.confirmed and t.hits >= self.p.confirm_hits:
            t.confirmed = True
            self.confirmed_total += 1
