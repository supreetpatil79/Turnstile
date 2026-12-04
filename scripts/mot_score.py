"""Score DeepStream's per-camera boxes against MOT17 ground truth with TrackEval (the MOTChallenge scorer).

    python scripts/mot_score.py --run results/mot17/NAME --mot ~/datasets/mot17det/train

Input: <run>/<seq>.tracks.jsonl and <seq>.dets.jsonl from `floorsense_ds.py --box-log/--det-log`
(scripts/mot17_run.sh). Output: <run>/scores.json and
a table on stdout, per sequence and combined, in two scopes:

  all        every ground-truth frame. A frame the scheduler kept from the detector has no boxes, so its
             people count as missed: what a counter downstream actually gets.
  processed  only the frames the detector ran on: the detector and tracker's own accuracy.

Detection: the detector's person boxes before the tracker, each given its own id, so CLEAR's matching is
plain per-frame IoU >= 0.5 matching: recall and precision. Tracking: the tracker's boxes and ids, scored as
MOTA, IDF1 and HOTA. TrackEval's MOT17 preprocessing applies to both: pedestrians marked for evaluation are
the targets, and boxes on static people, people on vehicles, distractors and reflections are dropped first.
"""

from __future__ import annotations

import argparse
import configparser
import json
import shutil
from pathlib import Path

import numpy as np

# TrackEval (master, 12c8791) still uses the numpy aliases that numpy 2 removed
for _alias, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _type)

import trackeval  # noqa: E402

SCOPES = ("all", "processed")


def load_boxes(path: Path) -> dict[int, list]:
    """frame -> [[track id or -1, left, top, width, height, confidence], ...] for every processed frame."""
    frames: dict[int, list] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        frames.setdefault(r["frame"], []).extend(r["objs"])
    return frames


def mot_rows(frames: dict[int, list], tracked: bool, length: int) -> list[str]:
    """MOTChallenge rows. tracked=True: tracker ids, untracked boxes left out. False: one id per box."""
    rows, next_id = [], 1
    for f in sorted(frames):
        if not 1 <= f <= length:
            continue
        for oid, x, y, w, h, c in frames[f]:
            if tracked and oid < 0:
                continue
            if tracked:
                i = oid + 1  # NvDCF ids start at 0; MOTChallenge ids are positive
            else:
                i, next_id = next_id, next_id + 1
            rows.append(f"{f},{i},{x},{y},{w},{h},{c},-1,-1,-1")
    return rows


def gt_rows(gt: Path, keep: set[int] | None) -> list[str]:
    lines = gt.read_text().splitlines()
    return [ln for ln in lines if keep is None or int(ln.split(",")[0]) in keep]


def evaluate(work: Path, seqs: dict[str, int], tracker: str, metrics: list) -> dict:
    ev = trackeval.Evaluator.get_default_eval_config()
    ev.update(
        USE_PARALLEL=False,
        PRINT_RESULTS=False,
        PRINT_CONFIG=False,
        TIME_PROGRESS=False,
        OUTPUT_SUMMARY=False,
        OUTPUT_DETAILED=False,
        PLOT_CURVES=False,
        DISPLAY_LESS_PROGRESS=True,
    )
    ds = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds.update(
        GT_FOLDER=str(work / "gt"),
        TRACKERS_FOLDER=str(work / "trackers"),
        BENCHMARK="MOT17",
        SPLIT_TO_EVAL="train",
        TRACKERS_TO_EVAL=[tracker],
        SEQ_INFO=seqs,
        PRINT_CONFIG=False,
    )
    res, _ = trackeval.Evaluator(ev).evaluate([trackeval.datasets.MotChallenge2DBox(ds)], metrics)
    return res["MotChallenge2DBox"][tracker]


def detection_scores(r: dict) -> dict:
    c = r["pedestrian"]["CLEAR"]
    return {
        "det_recall": round(100 * float(c["CLR_Re"]), 1),
        "det_precision": round(100 * float(c["CLR_Pr"]), 1),
        "gt_boxes": int(c["CLR_TP"] + c["CLR_FN"]),
    }


def tracking_scores(r: dict) -> dict:
    p = r["pedestrian"]
    return {
        "MOTA": round(100 * float(p["CLEAR"]["MOTA"]), 1),
        "IDF1": round(100 * float(p["Identity"]["IDF1"]), 1),
        "HOTA": round(100 * float(np.mean(p["HOTA"]["HOTA"])), 1),
        "IDSW": int(p["CLEAR"]["IDSW"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--mot", type=Path, required=True, help="MOT17 train directory")
    args = ap.parse_args()

    seqs, lengths, processed, dets = [], {}, {}, {}
    for box_file in sorted(args.run.glob("MOT17-*.tracks.jsonl")):
        seq = box_file.name.removesuffix(".tracks.jsonl")
        c = configparser.ConfigParser()
        c.read(args.mot / seq / "seqinfo.ini")
        seqs.append(seq)
        lengths[seq] = int(c["Sequence"]["seqLength"])
        processed[seq] = load_boxes(box_file)
        dets[seq] = load_boxes(args.run / f"{seq}.dets.jsonl")

    scores: dict = {}
    for scope in SCOPES:
        work = args.run / "trackeval" / scope
        shutil.rmtree(work, ignore_errors=True)
        for seq in seqs:
            keep = None if scope == "all" else set(processed[seq])
            gdir = work / "gt" / "MOT17-train" / seq
            (gdir / "gt").mkdir(parents=True)
            shutil.copy(args.mot / seq / "seqinfo.ini", gdir / "seqinfo.ini")
            (gdir / "gt" / "gt.txt").write_text("\n".join(gt_rows(args.mot / seq / "gt" / "gt.txt", keep)) + "\n")
            for name, frames, tracked in (("detections", dets[seq], False), ("tracks", processed[seq], True)):
                tdir = work / "trackers" / "MOT17-train" / name / "data"
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / f"{seq}.txt").write_text("\n".join(mot_rows(frames, tracked, lengths[seq])) + "\n")
        info = {s: lengths[s] for s in seqs}
        # detections get CLEAR only: with one id per box, Identity and HOTA build id-by-id matrices
        # (47k x 47k for MOT17-04) for numbers that mean nothing without real ids
        res_det = evaluate(work, info, "detections", [trackeval.metrics.CLEAR()])
        res_trk = evaluate(
            work, info, "tracks", [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        )
        scores[scope] = {}
        for seq in [*seqs, "COMBINED_SEQ"]:
            det, trk = detection_scores(res_det[seq]), tracking_scores(res_trk[seq])
            n_proc = sum(len(processed[s]) for s in seqs) if seq == "COMBINED_SEQ" else len(processed[seq])
            n_all = sum(lengths.values()) if seq == "COMBINED_SEQ" else lengths[seq]
            scores[scope][seq] = {
                "frames_processed_pct": round(100 * n_proc / n_all, 1),
                "det_recall": det["det_recall"],
                "det_precision": det["det_precision"],
                "MOTA": trk["MOTA"],
                "IDF1": trk["IDF1"],
                "HOTA": trk["HOTA"],
                "IDSW": trk["IDSW"],
                "gt_boxes": det["gt_boxes"],
            }
    (args.run / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    for scope in SCOPES:
        print(f"\n[{scope} frames]")
        print(f"{'sequence':14} {'proc%':>6} {'recall':>7} {'prec':>6} {'MOTA':>6} {'IDF1':>6} {'HOTA':>6} {'IDSW':>5}")
        for seq, s in scores[scope].items():
            print(
                f"{seq:14} {s['frames_processed_pct']:6.1f} {s['det_recall']:7.1f} {s['det_precision']:6.1f} "
                f"{s['MOTA']:6.1f} {s['IDF1']:6.1f} {s['HOTA']:6.1f} {s['IDSW']:5d}"
            )


if __name__ == "__main__":
    main()
