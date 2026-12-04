"""How well does the person detector see what the pipeline streams? Scored on the substream clip itself.

Real footage, MOT17 ground truth (IoU 0.5, pedestrians with the "consider" flag; detections on
static people, reflections and distractors are ignored, as in the MOT detection benchmark):

    python scripts/detector_recall.py mot --clip media/real/MOT17-04_sub.mp4 \
        --gt ~/datasets/mot17det/train/MOT17-04 --weights yolo11n.engine

Rendered footage (turnstile schedule-eval): truth.json lists who was drawn per frame but not their
boxes, so this reports a count-based upper bound on recall, sum(min(dets, people)) / sum(people):

    python scripts/detector_recall.py render --video results/schedule-busy/video --weights yolo11n.engine
"""

from __future__ import annotations

import argparse
import configparser
import json
from pathlib import Path

import av
import numpy as np

PEDESTRIAN, IGNORED = 1, (2, 7, 8, 12)  # MOT17 classes: person on vehicle, static person, distractor, reflection


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes, (n, 4) x (m, 4) -> (n, m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match(dets: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching by IoU. Returns (gt matched mask, det matched mask)."""
    m = iou(dets, gt)
    gt_hit, det_hit = np.zeros(len(gt), bool), np.zeros(len(dets), bool)
    for flat in np.argsort(-m, axis=None):
        d, g = divmod(int(flat), max(1, len(gt)))
        if m[d, g] < thr:
            break
        if not det_hit[d] and not gt_hit[g]:
            det_hit[d], gt_hit[g] = True, True
    return gt_hit, det_hit


def load_mot_gt(seq_dir: Path) -> tuple[dict[int, np.ndarray], float, tuple[int, int]]:
    """gt.txt -> {frame: rows of (x1, y1, x2, y2, class, consider, visibility)}, plus fps and image size."""
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    s = ini["Sequence"]
    rows = np.loadtxt(seq_dir / "gt" / "gt.txt", delimiter=",")
    by_frame: dict[int, list[list[float]]] = {}
    for r in rows:
        f, _, x, y, w, h, consider, cls, vis = r[:9]
        by_frame.setdefault(int(f), []).append([x, y, x + w, y + h, cls, consider, vis])
    return (
        {k: np.array(v) for k, v in by_frame.items()},
        float(s["frameRate"]),
        (int(s["imWidth"]), int(s["imHeight"])),
    )


def frames(clip: Path, every: int):
    with av.open(str(clip)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i % every == 0:
                yield i, f.to_ndarray(format="rgb24")


def detector(weights: str, imgsz: tuple[int, int], conf: float):
    from ultralytics import YOLO

    from turnstile.pipeline.detect import result_boxes, to_list

    model = YOLO(weights, task="detect")

    def run(img: np.ndarray) -> np.ndarray:
        r = model.predict(img, classes=[0], imgsz=list(imgsz), conf=conf, verbose=False)
        return np.array(to_list(result_boxes(r)[0])).reshape(-1, 4)

    return run


def cmd_mot(a) -> dict:
    gt, src_fps, (w0, h0) = load_mot_gt(Path(a.gt).expanduser())
    det = detector(a.weights, a.imgsz, a.conf)
    tot = {"gt": 0, "hit": 0, "gt_vis50": 0, "hit_vis50": 0, "dets": 0, "tp": 0, "ignored": 0, "frames": 0}
    for i, img in frames(Path(a.clip), a.every):
        h, w = img.shape[:2]
        f_src = round(i * src_fps / a.clip_fps) + 1  # the clip was resampled to clip_fps from the source rate
        rows = gt.get(f_src)
        if rows is None:
            continue
        rows = rows.copy()
        rows[:, [0, 2]] *= w / w0
        rows[:, [1, 3]] *= h / h0
        peds = rows[(rows[:, 4] == PEDESTRIAN) & (rows[:, 5] == 1)]
        ign = rows[np.isin(rows[:, 4], IGNORED)]
        d = det(img)
        gt_hit, det_hit = match(d, peds[:, :4])
        rest = d[~det_hit]
        ignored = int((iou(rest, ign[:, :4]).max(axis=1, initial=0) >= 0.5).sum()) if len(rest) else 0
        vis50 = peds[:, 6] >= 0.5
        tot["frames"] += 1
        tot["gt"] += len(peds)
        tot["hit"] += int(gt_hit.sum())
        tot["gt_vis50"] += int(vis50.sum())
        tot["hit_vis50"] += int(gt_hit[vis50].sum())
        tot["dets"] += len(d)
        tot["tp"] += int(det_hit.sum())
        tot["ignored"] += ignored
    scored = tot["dets"] - tot["ignored"]
    return {
        **tot,
        "recall": round(tot["hit"] / tot["gt"], 3) if tot["gt"] else None,
        "recall_visible50": round(tot["hit_vis50"] / tot["gt_vis50"], 3) if tot["gt_vis50"] else None,
        "precision": round(tot["tp"] / scored, 3) if scored else None,
        "people_per_frame": round(tot["gt"] / tot["frames"], 1) if tot["frames"] else None,
    }


def cmd_render(a) -> dict:
    video = Path(a.video)
    visible = json.loads((video / "truth.json").read_text())["visible"]
    det = detector(a.weights, a.imgsz, a.conf)
    people = found = n_frames = dets = 0
    for cam, per_frame in sorted(visible.items()):
        for i, img in frames(video / f"{cam}.mp4", a.every):
            if i >= len(per_frame):
                break
            n = len(per_frame[i])
            k = len(det(img))
            people += n
            found += min(k, n)
            dets += k
            n_frames += 1
    return {
        "frames": n_frames,
        "people": people,
        "detections": dets,
        "recall_upper_bound": round(found / people, 3) if people else None,
        "people_per_frame": round(people / n_frames, 2) if n_frames else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mot", "render"):
        p = sub.add_parser(name)
        p.add_argument("--weights", default="yolo11n.engine")
        p.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], help="h w")
        p.add_argument("--conf", type=float, default=0.25)
        p.add_argument("--every", type=int, default=5, help="score every Nth frame")
        p.add_argument("--out", help="also write the result as JSON here")
    sub.choices["mot"].add_argument("--clip", required=True)
    sub.choices["mot"].add_argument("--gt", required=True, help="MOT17 sequence directory (seqinfo.ini, gt/gt.txt)")
    sub.choices["mot"].add_argument("--clip-fps", type=float, default=25.0)
    sub.choices["render"].add_argument("--video", required=True, help="schedule-eval video directory")
    a = ap.parse_args()
    res = cmd_mot(a) if a.cmd == "mot" else cmd_render(a)
    res = {"cmd": a.cmd, "weights": a.weights, "imgsz": a.imgsz, "conf": a.conf, **res}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
