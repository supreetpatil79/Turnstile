"""Footfall, occupancy and queue measures. The same code scores ground truth and estimates,
so truth and estimate share one definition."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence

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

    def forget(self, keys: Iterable[Hashable]) -> None:
        """Drop the side each door last saw these identities on (they ended: closed or merged away)."""
        gone = set(keys)
        if gone:
            self.side = {k: v for k, v in self.side.items() if k[1] not in gone}

    def take(self) -> tuple[dict[str, int], dict[str, int]]:
        ins, outs = dict(self.ins), dict(self.outs)
        self.ins.clear()
        self.outs.clear()
        return ins, outs


class ZoneDwell:
    """Visits to a zone and how long they lasted (e.g. time in the queue lane).

    In a long, slow queue, trackers lose people and pick them up again under a new identity, which
    splits one wait into several short ones. Two defences:

    - stitching: an identity that vanishes *inside* the zone (not one seen walking out) and a new
      identity that appears within `stitch_m` of it within `stitch_s` are treated as one visit;
    - Little's law (wait = mean queue length / completed visits per second), which needs only the
      queue length, the measure fragmentation does not break, and the number of departures.
    """

    def __init__(
        self,
        polygon: np.ndarray,
        grace_s: float = 3.0,
        min_visit_s: float = 10.0,
        stitch_s: float = 8.0,
        stitch_m: float = 1.5,
    ):
        self.poly, self.grace, self.min_visit = polygon, grace_s, min_visit_s
        self.stitch_s, self.stitch_m = stitch_s, stitch_m
        self.open: dict[Hashable, list] = {}  # key -> [entered, last_inside, last_xy]
        self.vanished: list[list] = []  # [entered, last_inside, last_xy, t_vanished]
        self.visits: list[float] = []
        self._t0: float | None = None
        self._qlen_sum = 0.0
        self._ticks = 0
        self._t_last = 0.0

    def update(self, t: float, keys: Sequence[Hashable], xy: np.ndarray) -> int:
        """Returns how many tracked points are in the zone now."""
        if self._t0 is None:
            self._t0 = t
        self._t_last = t
        inside = point_in_polygon(xy, self.poly) if len(xy) else np.zeros(0, dtype=bool)
        present = set(keys)
        for key, ins, pos in zip(keys, inside, xy, strict=True):
            if not ins:
                continue
            if key in self.open:
                self.open[key][1] = t
                self.open[key][2] = pos
                continue
            entered = t
            # a new identity where an old one just vanished: the same person, picked up again
            best = None
            for i, v in enumerate(self.vanished):
                d = float(np.linalg.norm(v[2] - pos))
                if t - v[3] <= self.stitch_s and d <= self.stitch_m and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                entered = self.vanished.pop(best[1])[0]
            self.open[key] = [entered, t, pos]
        for key in list(self.open):
            entered, last, pos = self.open[key]
            if key not in present and t - last > 0:
                # gone without being seen to leave: maybe a lost track, hold it for stitching
                self.vanished.append([entered, last, pos, t])
                del self.open[key]
            elif t - last > self.grace:
                del self.open[key]
                self._close(entered, last)
        expired = [v for v in self.vanished if t - v[3] > self.stitch_s]
        self.vanished = [v for v in self.vanished if t - v[3] <= self.stitch_s]
        for v in expired:
            self._close(v[0], v[1])
        n = int(inside.sum())
        self._qlen_sum += n
        self._ticks += 1
        return n

    def _close(self, entered: float, last: float) -> None:
        if last - entered >= self.min_visit:
            self.visits.append(last - entered)

    def littles_wait(self) -> float | None:
        """Mean wait by Little's law over the current window: mean queue length / departure rate."""
        span = self._t_last - (self._t0 if self._t0 is not None else self._t_last)
        if not self.visits or span <= 0 or self._ticks == 0:
            return None
        return (self._qlen_sum / self._ticks) / (len(self.visits) / span)

    def take(self) -> list[float]:
        v, self.visits = self.visits, []
        self._t0, self._qlen_sum, self._ticks = self._t_last, 0.0, 0
        return v
