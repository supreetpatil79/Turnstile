"""Cross-camera fusion on WILDTRACK's 7 calibrated views, scored against its ground truth.

    python scripts/wildtrack_eval.py detect --root ~/datasets/wildtrack/Wildtrack_dataset --out results/wildtrack
    python scripts/wildtrack_eval.py score  --root ~/datasets/wildtrack/Wildtrack_dataset --out results/wildtrack

WILDTRACK (EPFL, CVLab/IDIAP): 7 overlapping 1080p views of one square, 400 annotated frames at 2 fps, each
person's position on a 480 x 1440 ground grid (2.5 cm cells, origin -300, -900 cm) and their box in every view.
Unpack Wildtrack_dataset_full.zip with scripts/wildtrack_unzip.py: its offsets wrap past 4 GiB and unzip refuses it.

detect: YOLO11n (the DeepStream model, at 640 px like the engine unless --imgsz, confidence 0.25, people only)
        on every annotated frame of every view; boxes to <out>/dets.jsonl. Runs on the CPU with --threads threads
        by default, so it can share the machine with a soak without touching the GPU (--device 0 for the GPU).
score:  per-view detector recall/precision against the annotated boxes (IoU >= 0.5), and precision over the
        detections standing inside the annotated ground area (only people inside it are annotated, so one
        outside is not a false positive); then each view's boxes are
        projected to the floor through its calibration (foot point = bottom centre), tracked per camera
        (turnstile.analytics.tracker.CameraTracker) and fused across cameras by position
        (turnstile.analytics.fusion.Fusion, the mode the DeepStream app uses). Scored on the floor with a 1 m
        match (the WILDTRACK convention): MODA, MOTA, IDF1, HOTA, plus unique-person counts against the number
        of annotated people. The same chain is also run on the annotated boxes ("oracle detections") to
        separate detector misses from tracking and fusion errors.
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CAMS = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]  # C1 .. C7
GRID_W, CELL_CM, ORIGIN_CM = 480, 2.5, (-300.0, -900.0)
AREA_M = ((-3.0, 9.0), (-9.0, 27.0))  # the annotated ground area, metres
FPS = 2.0
_UNIT = np.ones(32) / np.sqrt(32)


def position_to_floor(pid: int) -> np.ndarray:
    """Ground-grid position id -> floor metres."""
    return np.array([ORIGIN_CM[0] + CELL_CM * (pid % GRID_W), ORIGIN_CM[1] + CELL_CM * (pid // GRID_W)]) / 100.0


def _matrix(node: ET.Element) -> np.ndarray:
    rows, cols = int(node.findtext("rows")), int(node.findtext("cols"))
    return np.array([float(v) for v in node.findtext("data").split()]).reshape(rows, cols)


def calibration(root: Path, cam: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(K, R, t in cm) from WILDTRACK's OpenCV XML files."""
    import cv2

    intr = ET.parse(root / "calibrations" / "intrinsic_zero" / f"intr_{cam}.xml").getroot()
    K = _matrix(intr.find("camera_matrix"))
    extr = ET.parse(root / "calibrations" / "extrinsic" / f"extr_{cam}.xml").getroot()
    rvec = np.array([float(v) for v in extr.findtext("rvec").split()])
    tvec = np.array([float(v) for v in extr.findtext("tvec").split()])
    R, _ = cv2.Rodrigues(rvec)
    return K, R, tvec


@dataclass
class View:
    """A WILDTRACK camera as turnstile's tracker sees one: a name, a floor position, image -> floor metres."""

    name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    position: np.ndarray = field(init=False)
    _inv: np.ndarray = field(init=False)

    def __post_init__(self):
        H = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.t])  # floor (X, Y, 1) cm -> image
        self._inv = np.linalg.inv(H)
        self.position = (-self.R.T @ self.t)[:2] / 100.0

    def image_to_floor(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 2)
        h = np.column_stack([uv, np.ones(len(uv))]) @ self._inv.T
        return h[:, :2] / h[:, 2:3] / 100.0

    def floor_to_image(self, xy_m: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy_m, float).reshape(-1, 2) * 100.0
        h = np.column_stack([xy, np.ones(len(xy))]) @ np.linalg.inv(self._inv).T
        return h[:, :2] / h[:, 2:3]


@dataclass
class Det:
    foot: np.ndarray
    emb: np.ndarray = field(default_factory=lambda: _UNIT.copy())
    gt_id: int = -1


def frames(root: Path) -> list[int]:
    return sorted(int(p.stem) for p in (root / "annotations_positions").glob("*.json"))


def annotations(root: Path, frame: int) -> list[dict]:
    return json.loads((root / "annotations_positions" / f"{frame:08d}.json").read_text())


def cmd_detect(args) -> None:
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    t0, n = time.time(), 0
    with (out / "dets.jsonl").open("w") as f:
        for fr in frames(root):
            for c in range(len(CAMS)):
                img = root / "Image_subsets" / f"C{c + 1}" / f"{fr:08d}.png"
                r = model.predict(
                    str(img), imgsz=args.imgsz, conf=0.25, classes=[0], device=args.device, verbose=False
                )[0]
                boxes = r.boxes.xyxy.cpu().numpy().round(1).tolist()
                conf = r.boxes.conf.cpu().numpy().round(3).tolist()
                f.write(json.dumps({"frame": fr, "view": c, "boxes": boxes, "conf": conf}) + "\n")
                n += 1
    meta = {"images": n, "seconds": round(time.time() - t0, 1), "weights": args.weights, "imgsz": args.imgsz}
    meta["conf"] = 0.25
    meta.update(device=args.device, threads=args.threads)
    (out / "detect.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and b (M, 4), xyxy."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def matches(g: np.ndarray, d: np.ndarray, min_iou: float = 0.5) -> int:
    """Annotated boxes matched one-to-one to detections at IoU >= min_iou."""
    m = iou(g, d)
    if not m.size:
        return 0
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(-m)
    return int(sum(m[r, c] >= min_iou for r, c in zip(rows, cols, strict=True)))


def gt_boxes(ann: list[dict], view: int) -> np.ndarray:
    out = []
    for p in ann:
        v = p["views"][view]
        if v["xmin"] >= 0 and v["xmax"] > v["xmin"]:
            out.append([v["xmin"], v["ymin"], v["xmax"], v["ymax"]])
    return np.array(out, float).reshape(-1, 4)


def in_area(xy: np.ndarray) -> np.ndarray:
    (x0, x1), (y0, y1) = AREA_M
    return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)


def run_chain(views: list[View], per_frame_boxes: dict[int, dict[int, np.ndarray]], gt: dict[int, list[dict]]) -> dict:
    """Per-camera floor tracking -> position fusion -> floor metrics and counts."""
    from turnstile.analytics.fusion import Fusion
    from turnstile.analytics.metrics import TrackingEval
    from turnstile.analytics.tracker import CameraTracker

    trackers = [CameraTracker(v, 1 / FPS) for v in views]  # type: ignore[arg-type]
    fusion, ev = Fusion("position"), TrackingEval(match_m=1.0)
    count_err, gids_seen, gid_frames = [], set(), Counter()
    for k, fr in enumerate(sorted(gt)):
        t = k / FPS
        local = []
        for c, tr in enumerate(trackers):
            boxes = per_frame_boxes.get(fr, {}).get(c, np.zeros((0, 4)))
            feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]) if len(boxes) else np.zeros((0, 2))
            keep = in_area(views[c].image_to_floor(feet)) if len(feet) else np.zeros(0, bool)
            local += tr.step([Det(f) for f in feet[keep]])
        glob = [g for g in fusion.step(t, local) if in_area(np.asarray(g.pos).reshape(1, 2))[0]]
        g_xy = np.array([position_to_floor(p["positionID"]) for p in gt[fr]]).reshape(-1, 2)
        g_ids = [p["personID"] for p in gt[fr]]
        tr_xy = np.array([g.pos for g in glob]).reshape(-1, 2)
        ev.update(g_ids, g_xy, [g.gid for g in glob], tr_xy)
        count_err.append(len(glob) - len(g_ids))
        for g in glob:
            gids_seen.add(g.gid)
            gid_frames[g.gid] += 1
    people = len({p["personID"] for fr in gt for p in gt[fr]})
    scores = ev.compute()
    scores.update(
        {
            "people_annotated": people,
            "global_ids": len(gids_seen),
            "global_ids_seen_3_frames": sum(1 for n in gid_frames.values() if n >= 3),
            "per_camera_confirmed_sum": sum(tr.confirmed_total for tr in trackers),
            "count_per_frame_mae": round(float(np.mean(np.abs(count_err))), 2),
            "count_per_frame_bias": round(float(np.mean(count_err)), 2),
            "people_per_frame_mean": round(float(np.mean([len(gt[fr]) for fr in gt])), 1),
        }
    )
    return scores


def calibration_check(views: list[View], gt: dict[int, list[dict]]) -> list[dict]:
    """Each annotated floor position projected into each view, against the bottom centre of its annotated box:
    pixel error per view. A wrong calibration or grid convention shows up here before it shows up as bad scores."""
    out = []
    for c, v in enumerate(views):
        err = []
        for fr in gt:
            for p in gt[fr]:
                b = p["views"][c]
                if b["xmin"] < 0 or b["xmax"] <= b["xmin"]:
                    continue
                uv = v.floor_to_image(position_to_floor(p["positionID"]))[0]
                err.append(float(np.hypot(uv[0] - (b["xmin"] + b["xmax"]) / 2, uv[1] - b["ymax"])))
        out.append(
            {"view": f"C{c + 1}", "boxes": len(err), "median_px": round(float(np.median(err)), 1) if err else None}
        )
    return out


def cmd_score(args) -> None:
    root, out = Path(args.root), Path(args.out)
    views = [View(name, *calibration(root, name)) for name in CAMS]
    gt = {fr: annotations(root, fr) for fr in frames(root)}
    dets: dict[int, dict[int, np.ndarray]] = {}
    det_tp = det_fp = det_gt = 0
    per_view = []
    for line in (out / "dets.jsonl").read_text().splitlines():
        r = json.loads(line)
        dets.setdefault(r["frame"], {})[r["view"]] = np.array(r["boxes"], float).reshape(-1, 4)
    in_tp = in_fp = 0
    for c in range(len(CAMS)):
        tp = fp = n = tp_in = fp_in = 0
        for fr in gt:
            g, d = gt_boxes(gt[fr], c), dets.get(fr, {}).get(c, np.zeros((0, 4)))
            # only people inside the ground area are annotated: a detection standing outside it is not a
            # false positive, so precision is also given over the detections whose foot point is inside
            feet = np.column_stack([(d[:, 0] + d[:, 2]) / 2, d[:, 3]])
            d_in = d[in_area(views[c].image_to_floor(feet))] if len(d) else d
            matched, matched_in = matches(g, d), matches(g, d_in)
            tp, fp, n = tp + matched, fp + len(d) - matched, n + len(g)
            tp_in, fp_in = tp_in + matched_in, fp_in + len(d_in) - matched_in
        per_view.append(
            {
                "view": f"C{c + 1}",
                "recall": round(tp / max(1, n), 3),
                "precision": round(tp / max(1, tp + fp), 3),
                "precision_in_area": round(tp_in / max(1, tp_in + fp_in), 3),
                "gt_boxes": n,
            }
        )
        det_tp, det_fp, det_gt = det_tp + tp, det_fp + fp, det_gt + n
        in_tp, in_fp = in_tp + tp_in, in_fp + fp_in
    oracle = {fr: {c: gt_boxes(gt[fr], c) for c in range(len(CAMS))} for fr in gt}
    result = {
        "frames": len(gt),
        "calibration_check": calibration_check(views, gt),
        "detector": {
            "recall": round(det_tp / max(1, det_gt), 3),
            "precision": round(det_tp / max(1, det_tp + det_fp), 3),
            "precision_in_area": round(in_tp / max(1, in_tp + in_fp), 3),
            "per_view": per_view,
        },
        "yolo_chain": run_chain(views, dets, gt),
        "oracle_chain": run_chain(views, oracle, gt),
    }
    (out / "scores.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("detect")
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="results/wildtrack")
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640, help="detector input size (the DeepStream engine: 640)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(fn=cmd_detect)
    p = sub.add_parser("score")
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="results/wildtrack")
    p.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
