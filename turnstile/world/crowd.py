"""Visitors: arrive at doors (Poisson, time-varying), browse, maybe queue at the counter, leave.

Ground truth is the true position of every visitor at every tick plus queue join/serve
times. Footfall truth is computed later from these positions with the same door-line
rule the analytics use, so truth and estimate share one definition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import Layout

APPEARANCE_DIM = 32


@dataclass
class Visitor:
    id: int
    pos: np.ndarray
    speed: float
    appearance: np.ndarray
    tasks: list[tuple]
    entered_door: str
    born: float
    queue_join: float | None = None
    service_start: float | None = None
    service_end: float | None = None
    dwell_until: float | None = None
    done: bool = False


@dataclass
class CrowdParams:
    arrivals_per_min: float = 15.0  # whole building, at the base level
    rush: tuple[float, float, float] = (10.0, 20.0, 2.2)  # (start min, end min, multiplier)
    p_queue: float = 0.35
    service_mean_s: float = 35.0
    max_queue: int = 13
    queue_spacing_m: float = 0.7
    stops: tuple[int, int] = (1, 3)
    dwell_s: tuple[float, float] = (10.0, 120.0)


@dataclass
class Crowd:
    layout: Layout
    params: CrowdParams
    rng: np.random.Generator
    visitors: list[Visitor] = field(default_factory=list)
    queue: list[int] = field(default_factory=list)  # visitor ids, head first
    finished: list[Visitor] = field(default_factory=list)
    _next_id: int = 0

    def _rate_per_s(self, t: float) -> float:
        start, end, mult = self.params.rush
        m = t / 60
        return self.params.arrivals_per_min / 60 * (mult if start <= m < end else 1.0)

    def _random_point(self, zone: str) -> np.ndarray:
        poly = self.layout.zones[zone]
        lo, hi = poly.min(axis=0) + 0.8, poly.max(axis=0) - 0.8
        return self.rng.uniform(lo, hi)

    def _spawn(self, t: float) -> None:
        door = self.layout.doors[self.rng.integers(len(self.layout.doors))]
        offset = self.rng.uniform(-0.8, 0.8) * door.half_width
        start = door.mid - door.inward * 1.0 + door.along * offset
        app = self.rng.normal(size=APPEARANCE_DIM)
        tasks: list[tuple] = [("walk", door.mid + door.inward * 3.0 + door.along * offset * 0.5)]
        for _ in range(self.rng.integers(self.params.stops[0], self.params.stops[1] + 1)):
            zone = str(self.rng.choice(["cafe", "shop", "atrium", "atrium"]))
            tasks += [("walk", self._random_point(zone)), ("dwell", float(self.rng.uniform(*self.params.dwell_s)))]
        if self.rng.random() < self.params.p_queue:
            tasks.append(("queue",))
        exit_door = self.layout.doors[self.rng.integers(len(self.layout.doors))]
        tasks += [
            ("walk", exit_door.mid + exit_door.inward * 2.5),
            ("walk", exit_door.mid - exit_door.inward * 1.2),
            ("leave",),
        ]
        v = Visitor(
            self._next_id, start, float(self.rng.uniform(1.0, 1.5)), app / np.linalg.norm(app), tasks, door.name, t
        )
        self._next_id += 1
        self.visitors.append(v)

    def _queue_slot(self, idx: int) -> np.ndarray:
        return self.layout.service_point + self.layout.queue_dir * (0.5 + idx * self.params.queue_spacing_m)

    def step(self, t: float, dt: float) -> None:
        for _ in range(self.rng.poisson(self._rate_per_s(t) * dt)):
            self._spawn(t)

        # serve the head of the queue
        if self.queue:
            head = self._by_id(self.queue[0])
            at_counter = np.linalg.norm(head.pos - self._queue_slot(0)) < 0.4
            if at_counter and head.service_start is None:
                head.service_start = t
                head.dwell_until = t + max(8.0, float(self.rng.exponential(self.params.service_mean_s)))
            if head.service_start is not None and head.dwell_until is not None and t >= head.dwell_until:
                head.service_end = t
                head.dwell_until = None
                self.queue.pop(0)
                head.tasks.pop(0)

        for v in self.visitors:
            self._advance(v, t, dt)
        done = [v for v in self.visitors if v.done]
        if done:
            self.finished += done
            self.visitors = [v for v in self.visitors if not v.done]

    def _by_id(self, vid: int) -> Visitor:
        return next(v for v in self.visitors if v.id == vid)

    def _walk_to(self, v: Visitor, target: np.ndarray, dt: float, speed: float | None = None) -> bool:
        delta = target - v.pos
        dist = float(np.linalg.norm(delta))
        step = (speed or v.speed) * dt
        if dist <= step or dist < 0.05:
            v.pos = target.copy()
            return True
        heading = delta / dist
        sway = np.array([-heading[1], heading[0]]) * self.rng.normal(0, 0.03)
        v.pos = v.pos + heading * step + sway
        return False

    def _advance(self, v: Visitor, t: float, dt: float) -> None:
        if not v.tasks:
            v.done = True
            return
        task = v.tasks[0]
        kind = task[0]
        if kind == "walk":
            if self._walk_to(v, task[1], dt):
                v.tasks.pop(0)
        elif kind == "dwell":
            if v.dwell_until is None:
                v.dwell_until = t + task[1]
            v.pos = v.pos + self.rng.normal(0, 0.02, 2)
            if t >= v.dwell_until:
                v.dwell_until = None
                v.tasks.pop(0)
        elif kind == "queue":
            if v.id not in self.queue:
                if len(self.queue) >= self.params.max_queue:
                    v.tasks.pop(0)  # too long, give up
                    return
                self.queue.append(v.id)
                v.queue_join = t
            idx = self.queue.index(v.id)
            self._walk_to(v, self._queue_slot(idx), dt, speed=min(v.speed, 0.9))
            # service completion is handled in step()
        elif kind == "leave":
            v.done = True

    @property
    def positions(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.visitors:
            return np.zeros((0, 2)), np.zeros(0, dtype=int)
        return np.array([v.pos for v in self.visitors]), np.array([v.id for v in self.visitors])

    def appearance(self, ids: np.ndarray) -> np.ndarray:
        lookup = {v.id: v.appearance for v in self.visitors}
        return np.array([lookup[i] for i in ids]) if len(ids) else np.zeros((0, APPEARANCE_DIM))


def wait_times(visitors: list[Visitor]) -> list[float]:
    return [
        v.service_start - v.queue_join for v in visitors if v.queue_join is not None and v.service_start is not None
    ]
