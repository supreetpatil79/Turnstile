"""Check that the direct TensorRT path (TrtEngine + person_boxes) finds the same people as Ultralytics.

Same engine, same input tensors (real frames resized to the engine size on the GPU), both paths:

    python scripts/compare_trt_paths.py --clip media/real/MOT17-04_sub.mp4 --engine yolo11n.engine
"""

from __future__ import annotations

import argparse
import json

import av
import torch
import torchvision
from ultralytics import YOLO

from turnstile.gpu.cuda_ingest import TrtEngine, person_boxes
from turnstile.pipeline.detect import result_boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--engine", default="yolo11n.engine")
    ap.add_argument("--imgsz", type=int, nargs=2, default=(384, 640))
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    h, w = a.imgsz
    frames = []
    with av.open(a.clip) as c:
        for f in c.decode(video=0):
            frames.append(torch.from_numpy(f.to_ndarray(width=w, height=h, format="rgb24")).permute(2, 0, 1))
            if len(frames) >= a.frames:
                break
    model, direct = YOLO(a.engine, task="detect"), TrtEngine(a.engine)
    n_ultra = n_direct = matched = 0
    worst_iou = 1.0
    for i in range(0, len(frames), a.batch):
        batch = torch.stack(frames[i : i + a.batch]).cuda().float() / 255.0
        ultra = result_boxes(model.predict(batch, classes=[0], imgsz=(h, w), verbose=False))
        mine = person_boxes(direct(batch))
        for u, m in zip(ultra, mine, strict=True):
            n_ultra, n_direct = n_ultra + len(u), n_direct + len(m)
            if len(u) and len(m):
                iou = torchvision.ops.box_iou(u.float(), m.float())
                best = iou.max(dim=1).values
                matched += int((best > 0.9).sum())
                hit = best[best > 0.9]
                if len(hit):
                    worst_iou = min(worst_iou, float(hit.min()))
    print(
        json.dumps(
            {
                "clip": a.clip,
                "frames": len(frames),
                "ultralytics_boxes": n_ultra,
                "direct_boxes": n_direct,
                "ultralytics_boxes_matched_iou_gt_0.9": matched,
                "worst_matched_iou": round(worst_iou, 4),
            }
        )
    )


if __name__ == "__main__":
    main()
