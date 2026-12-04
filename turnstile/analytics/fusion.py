"""Cross-camera identity: one visitor, however many cameras see them.

Each camera's tracker produces local tracks in floor metres. Fusion binds local tracks to
global identities:

1. A local track already bound keeps its identity.
2. A new local track is matched (Hungarian) against global identities:
   - seen right now by another camera (overlapping views): must be within `overlap_gate_m`
   - not seen right now (in a blind spot): must be reachable at walking speed since last
     seen, within `gap_window_s`; in `reid` mode its appearance must also agree
3. Two identities seen at the same time by disjoint cameras, within `merge_dist_m`
   for `merge_ticks` in a row, are merged (they were one person picked up twice).
4. An identity unseen for `gap_window_s` is closed.

`mode="position"` uses geometry only; `mode="reid"` adds appearance embeddings.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracker import LocalTrack


@dataclass
class FusionParams:
    overlap_gate_m: float = 1.5
    gap_window_s: float = 20.0
    max_speed_mps: float = 1.8
    gap_margin_m: float = 1.5
    max_gap_gate_m: float = 20.0
    reid_min: float = 0.5  # cosine similarity required to link across a blind spot
    reid_overlap_veto: float = 0.2  # same place, same time: appearance only vetoes if clearly different
    merge_dist_m: float = 0.9
    merge_ticks: int = 8
    merge_max_dv_mps: float = 0.5  # merged pairs must also move together
    emb_momentum: float = 0.9
    binding_ttl_s: float = 3.0


def params_for(mode: str) -> FusionParams:
    """Position alone cannot tell people apart, so it may only bridge short gaps; with
    appearance, a visitor can be re-linked minutes later anywhere in the building."""
    if mode == "position":
        return FusionParams(gap_window_s=8.0, max_gap_gate_m=12.0)
    return FusionParams(gap_window_s=180.0, max_gap_gate_m=45.0, reid_min=0.55)


@dataclass
class GlobalTrack:
    gid: int
    pos: np.ndarray
    vel: np.ndarray
    emb: np.ndarray
    born: float
    last_seen: float
    history: list[tuple[float, float, float]] = field(default_factory=list)
    cams: set[str] = field(default_factory=set)
    gt: Counter = field(default_factory=Counter)  # scoring only


class Fusion:
    def __init__(
        self,
        mode: str = "reid",
        params: FusionParams | None = None,
        keep_history: bool = True,
        keep_closed: bool = True,
    ):
        """keep_history / keep_closed: every track's path, and every finished track, for scoring a run
        afterwards. A live pipeline turns both off: kept for days they grow without bound (about 290 MB an
        hour with 30 cameras of crowded footage)."""
        assert mode in ("position", "reid")
        self.mode, self.p = mode, params or params_for(mode)
        self.keep_history, self.keep_closed = keep_history, keep_closed
        self.active: dict[int, GlobalTrack] = {}
        self.closed: list[GlobalTrack] = []
        self.just_closed: list[int] = []  # identities that ended in the last step (closed or merged away)
        self.binding: dict[tuple[str, int], int] = {}
        self.binding_seen: dict[tuple[str, int], float] = {}
        self.alias: dict[int, int] = {}
        self._merge_run: dict[tuple[int, int], int] = defaultdict(int)
        self._next = 0
        self.observed_now: set[int] = set()

    def _resolve(self, gid: int) -> int:
        while gid in self.alias:
            gid = self.alias[gid]
        return gid

    def _new(self, t: float, lt: LocalTrack) -> GlobalTrack:
        g = GlobalTrack(self._next, lt.pos.copy(), lt.vel.copy(), lt.emb.copy(), t, t)
        self._next += 1
        self.active[g.gid] = g
        return g

    def step(self, t: float, locals_: list[LocalTrack]) -> list[GlobalTrack]:
        self.just_closed = []
        obs: dict[int, list[LocalTrack]] = defaultdict(list)
        unbound: list[LocalTrack] = []
        for lt in locals_:
            key = (lt.cam, lt.id)
            self.binding_seen[key] = t
            gid = self.binding.get(key)
            gid = self._resolve(gid) if gid is not None else None
            if gid is not None and gid in self.active:
                obs[gid].append(lt)
            else:
                unbound.append(lt)

        if unbound:
            self._associate(t, unbound, obs)

        for gid, lts in obs.items():
            g = self.active[gid]
            g.pos = np.mean([lt.pos for lt in lts], axis=0)
            g.vel = np.mean([lt.vel for lt in lts], axis=0)
            e = self.p.emb_momentum * g.emb + (1 - self.p.emb_momentum) * np.mean([lt.emb for lt in lts], axis=0)
            g.emb = e / np.linalg.norm(e)
            g.last_seen = t
            g.cams = {lt.cam for lt in lts}
            if self.keep_history:
                g.history.append((t, float(g.pos[0]), float(g.pos[1])))
            for lt in lts:
                g.gt.update(lt.gt)  # cumulative counts; only the argmax is used
        self.observed_now = set(obs)

        self._merge(obs)

        for gid in [gid for gid, g in self.active.items() if t - g.last_seen > self.p.gap_window_s]:
            g = self.active.pop(gid)
            self.just_closed.append(gid)
            if self.keep_closed:
                self.closed.append(g)
        if self.just_closed and not self.keep_closed:
            # an alias only matters while it leads to a live identity
            self.alias = {a: b for a, b in self.alias.items() if self._resolve(b) in self.active}
        for key in [k for k, ts in self.binding_seen.items() if t - ts > self.p.binding_ttl_s]:
            self.binding_seen.pop(key)
            self.binding.pop(key, None)
        return [self.active[g] for g in self.observed_now if g in self.active]

    def _associate(self, t: float, unbound: list[LocalTrack], obs: dict[int, list[LocalTrack]]) -> None:
        """Bind new local tracks to identities.

        One-to-one within a camera (one person is never two tracks in one view), many-to-one
        across cameras: two cameras picking up the same person in the same tick must both be
        able to bind to that person. A single Hungarian over all cameras forbids that, and the
        camera that loses mints a duplicate identity, which then crosses the door line too.
        """
        cands = list(self.active.values())
        big = 1e6
        p = self.p
        refs: list[tuple[np.ndarray, float, bool, set[str]] | None] = []
        for g in cands:
            seen_by = obs.get(g.gid)
            if seen_by:
                refs.append(
                    (np.mean([o.pos for o in seen_by], axis=0), p.overlap_gate_m, False, {o.cam for o in seen_by})
                )
                continue
            dt = t - g.last_seen
            if dt > p.gap_window_s:
                refs.append(None)
                continue
            gate = min(p.gap_margin_m + p.max_speed_mps * dt, p.max_gap_gate_m)
            refs.append((g.pos + g.vel * min(dt, 2.0), gate, dt > 0.5, set()))

        by_cam: dict[str, list[int]] = defaultdict(list)
        for i, lt in enumerate(unbound):
            by_cam[lt.cam].append(i)

        assigned = set()
        for cam, idx in by_cam.items():
            if not cands:
                break
            cost = np.full((len(idx), len(cands)), big)
            for j, (g, ref) in enumerate(zip(cands, refs, strict=True)):
                if ref is None or cam in ref[3]:
                    continue  # expired, or this camera already sees g as someone else
                pos, gate, gap, _ = ref
                for r, i in enumerate(idx):
                    lt = unbound[i]
                    d = float(np.linalg.norm(lt.pos - pos))
                    if d > gate:
                        continue
                    c = d / gate
                    if self.mode == "reid":
                        sim = float(lt.emb @ g.emb)
                        if sim < (p.reid_min if gap else p.reid_overlap_veto):
                            continue
                        c += 1 - sim
                    elif gap:
                        c += 0.5
                    cost[r, j] = c
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] >= big:
                    continue
                lt, g = unbound[idx[r]], cands[c]
                self.binding[(lt.cam, lt.id)] = g.gid
                obs[g.gid].append(lt)
                assigned.add(idx[r])

        # Whatever is left is new. Several cameras often pick up the same person in the same
        # tick (a doorway seen by two cameras), so cluster simultaneous births across cameras
        # before minting identities; otherwise each camera mints its own and the person
        # crosses the door line twice.
        rest = [unbound[i] for i in range(len(unbound)) if i not in assigned]
        while rest:
            seed = rest.pop(0)
            g = self._new(t, seed)
            members = [seed]
            for lt in sorted(rest, key=lambda o: float(np.linalg.norm(o.pos - seed.pos))):
                if any(m.cam == lt.cam for m in members):
                    continue
                if float(np.linalg.norm(lt.pos - seed.pos)) > p.overlap_gate_m:
                    break
                if self.mode == "reid" and float(lt.emb @ seed.emb) < p.reid_overlap_veto:
                    continue
                members.append(lt)
            for m in members:
                if m is not seed:
                    rest.remove(m)
                self.binding[(m.cam, m.id)] = g.gid
                obs[g.gid].append(m)

    def _merge(self, obs: dict[int, list[LocalTrack]]) -> None:
        gids = [g for g in obs if g in self.active]
        if len(gids) < 2:
            self._merge_run.clear()
            return
        pos = np.array([self.active[g].pos for g in gids])
        d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
        close = np.argwhere(np.triu(d < self.p.merge_dist_m, 1))
        live = set()
        for a, b in close:
            ga, gb = self.active[gids[a]], self.active[gids[b]]
            if ga.cams & gb.cams:
                continue  # one camera sees both: two different people standing close
            if np.linalg.norm(ga.vel - gb.vel) > self.p.merge_max_dv_mps:
                continue
            if self.mode == "reid" and float(ga.emb @ gb.emb) < self.p.reid_overlap_veto:
                continue
            key = (min(ga.gid, gb.gid), max(ga.gid, gb.gid))
            live.add(key)
            self._merge_run[key] += 1
        self._merge_run = defaultdict(int, {k: v for k, v in self._merge_run.items() if k in live})
        for (a, b), n in list(self._merge_run.items()):
            if n >= self.p.merge_ticks and a in self.active and b in self.active:
                self._absorb(self.active[a], self.active[b])
                self._merge_run.pop((a, b), None)

    def _absorb(self, keep: GlobalTrack, gone: GlobalTrack) -> None:
        keep.history = sorted(keep.history + gone.history)
        keep.born = min(keep.born, gone.born)
        keep.gt.update(gone.gt)
        keep.cams |= gone.cams
        self.alias[gone.gid] = keep.gid
        self.just_closed.append(gone.gid)
        for key, gid in list(self.binding.items()):
            if gid == gone.gid:
                self.binding[key] = keep.gid
        del self.active[gone.gid]

    def all_tracks(self) -> list[GlobalTrack]:
        return self.closed + list(self.active.values())
