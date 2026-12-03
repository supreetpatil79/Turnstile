"""Standard multi-object tracking metrics on the floor plane.

MOTA, MODA, IDF1 and ID switches come from py-motmetrics; HOTA (with DetA, AssA, LocA)
follows the TrackEval algorithm (Luiten et al., IJCV 2020). Ground truth and hypotheses
are points in metres; a match needs them within `match_m` (1 m, the WILDTRACK
convention), and HOTA's similarity is 1 - distance / match_m.

Only ground truth inside the area some camera can see is scored: a person in a blind
spot cannot be tracked, and counting them would measure camera placement, not tracking.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable

import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)


class TrackingEval:
    def __init__(self, match_m: float = 1.0):
        self.match_m = match_m
        self.acc = mm.MOTAccumulator(auto_id=True)
        self._ids: dict[str, dict[Hashable, int]] = {"gt": {}, "tr": {}}
        self._frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (gt ids, tr ids, sim matrix)

    def _idx(self, kind: str, keys) -> np.ndarray:
        table = self._ids[kind]
        return np.array([table.setdefault(k, len(table)) for k in keys], dtype=int)

    def update(self, gt_keys: list, gt_xy: np.ndarray, tr_keys: list, tr_xy: np.ndarray) -> None:
        gt_xy = np.asarray(gt_xy, dtype=float).reshape(-1, 2)
        tr_xy = np.asarray(tr_xy, dtype=float).reshape(-1, 2)
        g, t = self._idx("gt", gt_keys), self._idx("tr", tr_keys)
        d2 = mm.distances.norm2squared_matrix(gt_xy, tr_xy, max_d2=self.match_m**2)
        self.acc.update(g.tolist(), t.tolist(), d2)
        if len(g) and len(t):
            d = np.sqrt(np.nan_to_num(d2, nan=np.inf))
            sim = np.clip(1.0 - d / self.match_m, 0.0, 1.0)
        else:
            sim = np.zeros((len(g), len(t)))
        self._frames.append((g, t, sim.astype(np.float32)))

    def compute(self) -> dict:
        mh = mm.metrics.create()
        s = mh.compute(
            self.acc,
            metrics=[
                "mota",
                "idf1",
                "idp",
                "idr",
                "num_switches",
                "num_misses",
                "num_false_positives",
                "num_objects",
                "motp",
            ],
            name="all",
        )
        row = s.loc["all"]
        n_obj = max(1, int(row["num_objects"]))
        out = {
            "MOTA": round(float(row["mota"]), 4),
            "MODA": round(1 - (int(row["num_misses"]) + int(row["num_false_positives"])) / n_obj, 4),
            "IDF1": round(float(row["idf1"]), 4),
            "IDP": round(float(row["idp"]), 4),
            "IDR": round(float(row["idr"]), 4),
            "ID_switches": int(row["num_switches"]),
            "MOTP_m": round(float(np.sqrt(row["motp"])), 3) if not np.isnan(row["motp"]) else None,
        }
        out.update(self._hota())
        return out

    def _hota(self) -> dict:
        n_gt, n_tr = len(self._ids["gt"]), len(self._ids["tr"])
        if n_gt == 0 or n_tr == 0:
            return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 0.0}

        # pass 1: global alignment between every gt id and tracker id
        potential = np.zeros((n_gt, n_tr))
        gt_count = np.zeros(n_gt)
        tr_count = np.zeros(n_tr)
        for g, t, sim in self._frames:
            gt_count[g] += 1
            tr_count[t] += 1
            if len(g) == 0 or len(t) == 0:
                continue
            denom = sim.sum(0, keepdims=True) + sim.sum(1, keepdims=True) - sim
            iou = np.divide(sim, denom, out=np.zeros_like(sim), where=denom > 1e-9)
            potential[np.ix_(g, t)] += iou
        align = potential / np.maximum(1e-9, gt_count[:, None] + tr_count[None, :] - potential)

        # pass 2: per-frame matching weighted by global alignment, at every alpha
        tp = np.zeros(len(ALPHAS))
        fn = np.zeros(len(ALPHAS))
        fp = np.zeros(len(ALPHAS))
        loc = np.zeros(len(ALPHAS))
        matches: list[defaultdict[tuple[int, int], int]] = [defaultdict(int) for _ in ALPHAS]
        for g, t, sim in self._frames:
            if len(g) == 0 or len(t) == 0:
                fn += len(g)
                fp += len(t)
                continue
            score = align[np.ix_(g, t)] * sim
            rows, cols = linear_sum_assignment(-score)
            ok_sim = sim[rows, cols]
            for a, alpha in enumerate(ALPHAS):
                keep = ok_sim >= alpha - 1e-9
                k = int(keep.sum())
                tp[a] += k
                fn[a] += len(g) - k
                fp[a] += len(t) - k
                loc[a] += float(ok_sim[keep].sum())
                for r, c in zip(rows[keep], cols[keep], strict=True):
                    matches[a][(g[r], t[c])] += 1

        det_a = tp / np.maximum(1.0, tp + fn + fp)
        ass_a = np.zeros(len(ALPHAS))
        for a in range(len(ALPHAS)):
            if tp[a] == 0:
                continue
            total = 0.0
            for (gi, ti), m in matches[a].items():
                total += m * m / max(1.0, gt_count[gi] + tr_count[ti] - m)
            ass_a[a] = total / tp[a]
        hota = np.sqrt(det_a * ass_a)
        loc_a = np.maximum(1e-10, loc) / np.maximum(1e-10, tp)  # TrackEval: 1 where nothing matched
        return {
            "HOTA": round(float(hota.mean()), 4),
            "DetA": round(float(det_a.mean()), 4),
            "AssA": round(float(ass_a.mean()), 4),
            "LocA": round(float(loc_a.mean()), 4),
        }
