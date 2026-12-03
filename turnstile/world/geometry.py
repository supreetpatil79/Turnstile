"""Pinhole cameras over a flat floor, in metres.

World: X east, Y north, Z up, floor at Z = 0. Camera frame (OpenCV): x right, y down,
z forward. A camera is placed by position, yaw (0 = facing +X, counter-clockwise),
downward pitch and horizontal field of view. Its floor homography maps floor (X, Y)
to pixels; the inverse maps a detection's foot point back to metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Camera:
    name: str
    x: float
    y: float
    height: float
    yaw_deg: float
    pitch_deg: float
    hfov_deg: float = 90.0
    width: int = 1920
    height_px: int = 1080
    max_range_m: float = 18.0
    K: np.ndarray = field(init=False, repr=False)
    R: np.ndarray = field(init=False, repr=False)
    t: np.ndarray = field(init=False, repr=False)
    H_floor: np.ndarray = field(init=False, repr=False)  # floor (X, Y, 1) -> pixel
    H_inv: np.ndarray = field(init=False, repr=False)  # pixel -> floor

    def __post_init__(self) -> None:
        yaw, pitch = math.radians(self.yaw_deg), math.radians(self.pitch_deg)
        f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
        r = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        d = np.cross(f, r)
        self.R = np.stack([r, d, f])
        C = np.array([self.x, self.y, self.height])
        self.t = -self.R @ C
        fx = (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)
        self.K = np.array([[fx, 0, self.width / 2], [0, fx, self.height_px / 2], [0, 0, 1.0]])
        self.H_floor = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.t])
        self.H_inv = np.linalg.inv(self.H_floor)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> pixels (N, 2) and depth along the optical axis (N,)."""
        cam = pts @ self.R.T + self.t
        z = cam[:, 2]
        uv = cam @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            px = uv[:, :2] / uv[:, 2:3]
        return px, z

    def image_to_floor(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) -> floor metres (N, 2), assuming the pixel lies on the floor."""
        h = np.column_stack([uv, np.ones(len(uv))]) @ self.H_inv.T
        return h[:, :2] / h[:, 2:3]

    def sees_floor(self, xy: np.ndarray) -> np.ndarray:
        """Which floor points (N, 2) fall inside this camera's image and range."""
        px, z = self.project(np.column_stack([xy, np.zeros(len(xy))]))
        dist = np.linalg.norm(xy - self.position, axis=1)
        return (
            (z > 0.1)
            & (px[:, 0] >= 0)
            & (px[:, 0] < self.width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < self.height_px)
            & (dist <= self.max_range_m)
        )


def segments_cross(p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Does the move p0 -> p1 cross segment a-b?"""

    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2 = orient(a, b, p0), orient(a, b, p1)
    o3, o4 = orient(p0, p1, a), orient(p0, p1, b)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def point_in_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised even-odd test: points (N, 2) inside polygon (M, 2)."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= crosses
        j = i
    return inside
