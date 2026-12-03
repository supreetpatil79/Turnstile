"""A building floor: doors, zones, a service counter with a queue lane, and calibrated cameras."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Camera, point_in_polygon


@dataclass
class Door:
    name: str
    a: np.ndarray
    b: np.ndarray
    inward: np.ndarray  # unit normal pointing into the building
    count_offset: float = 1.5  # counting line sits this far inside the doorway

    @property
    def mid(self) -> np.ndarray:
        return (self.a + self.b) / 2

    @property
    def along(self) -> np.ndarray:
        v = self.b - self.a
        return v / np.linalg.norm(v)

    @property
    def half_width(self) -> float:
        return float(np.linalg.norm(self.b - self.a)) / 2

    @property
    def line_point(self) -> np.ndarray:
        return self.mid + self.inward * self.count_offset


@dataclass
class Layout:
    width: float
    depth: float
    doors: list[Door]
    zones: dict[str, np.ndarray]  # name -> polygon (M, 2)
    service_point: np.ndarray  # head of the queue
    queue_dir: np.ndarray  # unit vector the queue grows along
    queue_zone: str
    cameras: list[Camera] = field(default_factory=list)

    def zone_of(self, xy: np.ndarray) -> dict[str, np.ndarray]:
        return {name: point_in_polygon(xy, poly) for name, poly in self.zones.items()}

    def coverage(self, step: float = 0.5) -> dict:
        """Fraction of the floor seen by 0, 1, 2+ cameras."""
        xs, ys = np.meshgrid(np.arange(step / 2, self.width, step), np.arange(step / 2, self.depth, step))
        pts = np.column_stack([xs.ravel(), ys.ravel()])
        seen = np.sum([c.sees_floor(pts) for c in self.cameras], axis=0)
        n = len(pts)
        return {
            "none": round(float((seen == 0).sum()) / n, 3),
            "one": round(float((seen == 1).sum()) / n, 3),
            "two_plus": round(float((seen >= 2).sum()) / n, 3),
        }


def _rect(x0, y0, x1, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def mall_atrium() -> Layout:
    """40 x 24 m atrium: three doors, a cafe, a shop, and a service counter with a queue.

    Nine cameras at 3.5 m. Door cameras overlap the atrium cameras; parts of the floor
    are seen by none, so a visitor regularly disappears and reappears.
    """
    doors = [
        Door("north", np.array([18.0, 24.0]), np.array([22.0, 24.0]), np.array([0.0, -1.0])),
        Door("west", np.array([0.0, 10.0]), np.array([0.0, 14.0]), np.array([1.0, 0.0])),
        Door("east", np.array([40.0, 4.0]), np.array([40.0, 8.0]), np.array([-1.0, 0.0])),
    ]
    zones = {
        "cafe": _rect(4, 15, 12, 22),
        "shop": _rect(28, 14, 36, 22),
        "queue": _rect(18.5, 1.0, 21.5, 10.0),
        "atrium": _rect(0, 0, 40, 24),
    }
    cams = [
        Camera("cam01", 20.0, 19.0, 3.5, 90, 35),  # north door, facing out
        Camera("cam02", 5.0, 12.0, 3.5, 180, 35),  # west door, facing out
        Camera("cam03", 35.0, 6.0, 3.5, 0, 35),  # east door, facing out
        Camera("cam04", 25.0, 5.5, 3.5, 180, 40),  # queue, side-on across the lane
        Camera("cam05", 2.0, 23.0, 3.5, -40, 35),  # cafe
        Camera("cam06", 38.0, 23.0, 3.5, -140, 35),  # shop
        Camera("cam07", 10.0, 0.5, 3.5, 90, 30),  # atrium south-west, looking north
        Camera("cam08", 30.0, 0.5, 3.5, 90, 30),  # atrium south-east, looking north
        Camera("cam09", 20.0, 12.5, 3.5, 90, 35),  # centre, looking north (overlaps cam01)
    ]
    return Layout(
        width=40.0,
        depth=24.0,
        doors=doors,
        zones=zones,
        service_point=np.array([20.0, 1.5]),
        queue_dir=np.array([0.0, 1.0]),
        queue_zone="queue",
        cameras=cams,
    )
