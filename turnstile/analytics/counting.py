"""Footfall, occupancy and queue measures. The same code scores ground truth and estimates,
so truth and estimate share one definition."""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Iterable

import numpy as np

from ..world.geometry import point_in_polygon
from ..world.layout import Door


class DoorCounter:
    """Counts crossings of a line inside each doorway, with hysteresis.

    A tracked point is "outside" when it is more than `band_m` on the doorway side of the
    line and "inside" when more than `band_m` past it. Only a change between those two
    states counts, so someone dithering on the line counts once, not ten times.
    """

    def __init__(self, doors: list[Door], band_m: float = 1.0, span_margin_m: float = 1.0):
        self.doors, self.band, self.margin = doors, band_m, span_margin_m
        self.side: dict[tuple[str, Hashable], int] = {}
        self.ins: dict[str, int] = defaultdict(int)
        self.outs: dict[str, int] = defaultdict(int)

    def update(self, entities: Iterable[tuple[Hashable, np.ndarray]]) -> None:
        for key, pos in entities:
            for door in self.doors:
                rel = pos - door.line_point
                s = float(rel @ door.inward)
                a = abs(float(rel @ door.along))
                if a > door.half_width + self.margin + 2.0:
                    continue
                new = 1 if s > self.band else -1 if s < -self.band else 0
                if new == 0:
                    continue
                k = (door.name, key)
                old = self.side.get(k)
                self.side[k] = new
                if old is None or old == new or a > door.half_width + self.margin:
                    continue
                if new == 1:
                    self.ins[door.name] += 1
                else:
                    self.outs[door.name] += 1

    def take(self) -> tuple[dict[str, int], dict[str, int]]:
        ins, outs = dict(self.ins), dict(self.outs)
        self.ins.clear()
        self.outs.clear()
        return ins, outs


class ZoneDwell:
    """Visits to a zone and how long they lasted (e.g. time in the queue lane)."""

    def __init__(self, polygon: np.ndarray, grace_s: float = 3.0, min_visit_s: float = 10.0):
        self.poly, self.grace, self.min_visit = polygon, grace_s, min_visit_s
        self.open: dict[Hashable, list[float]] = {}  # key -> [entered, last_inside]
        self.visits: list[float] = []

    def update(self, t: float, keys: list[Hashable], xy: np.ndarray) -> int:
        """Returns how many tracked points are in the zone now."""
        inside = point_in_polygon(xy, self.poly) if len(xy) else np.zeros(0, dtype=bool)
        for key, ins in zip(keys, inside):
            if ins:
                if key in self.open:
                    self.open[key][1] = t
                else:
                    self.open[key] = [t, t]
        for key in [k for k, (_, last) in self.open.items() if t - last > self.grace]:
            entered, last = self.open.pop(key)
            if last - entered >= self.min_visit:
                self.visits.append(last - entered)
        return int(inside.sum())

    def take(self) -> list[float]:
        v, self.visits = self.visits, []
        return v
