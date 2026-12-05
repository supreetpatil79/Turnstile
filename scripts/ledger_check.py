"""Compare the pipeline's frame ledger with the buffers that really flowed (scripts/ds_ledger_probe.sh).

Per camera, from packets.jsonl (every buffer at the counting parser and at NVDEC), boxes.jsonl (every frame
out of the tracker) and metrics.txt (the ledger the app exported):
  parser     buffers, buffers without a PTS, repeated PTS, PTS going backwards, frames the gap rule calls lost
  decoded    frames out of NVDEC, and how many carry a PTS the parser never showed
  processed  frames out of the tracker, and how many carry a PTS the parser never showed
  ledger     received / processed / lost_upstream as exported

    python3 scripts/ledger_check.py results/ledger/NAME
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

NS = 1_000_000_000
FPS = 25.0


def gap_lost(pts: list[int]) -> int:
    """The ledger's rule (deepstream/app/logic.py SourceState.on_compressed) over a PTS sequence."""
    lost, last = 0, None
    for p in pts:
        if last is not None and p > last:
            missing = round((p - last) * FPS / NS) - 1
            if 0 < missing < FPS * 3600:
                lost += missing
        last = p
    return lost


def replay(records: list[dict]) -> dict[str, int]:
    """The parser's buffers, in order, through the ledger code as it is now (deepstream/app/logic.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deepstream.app.logic import SourceState

    st = SourceState("replay", FPS, "all", stride=1)
    for r in records:
        st.on_compressed(None if r["pts"] < 0 else r["pts"], r.get("size", 0), bool(r.get("key")), r["stage"])
    return {"received": st.counts["received"], "lost_upstream": st.counts["lost_upstream"]}


def never_arrived(pts: list[int], untimed: int) -> int:
    idx = {round(p * FPS / NS) for p in pts}
    if not idx:
        return 0
    return max(0, (max(idx) - min(idx) + 1) - len(idx) - untimed)


def ledger(metrics: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for m in re.finditer(r'^turnstile_frames_total\{cam="(\w+)",outcome="(\w+)"\} (\S+)$', metrics, re.M):
        out[m[1]][m[2]] = float(m[3])
    for m in re.finditer(r'^turnstile_received_frames_total\{cam="(\w+)"\} (\S+)$', metrics, re.M):
        out[m[1]]["received"] = float(m[2])
    return out


def main(out: Path) -> dict:
    # the ledger was scraped before the pipeline stopped: compare it with the buffers up to the scrape
    scraped = (out / "metrics.txt").stat().st_mtime if (out / "metrics.txt").exists() else float("inf")
    stages: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for line in (out / "packets.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["t"] <= scraped:
            stages[r["cam"]][r["stage"]].append(r)
    processed: dict[str, list[int]] = defaultdict(list)
    for line in (out / "boxes.jsonl").read_text().splitlines():
        r = json.loads(line)
        processed[r["cam"]].append(r["pts"])
    metrics = (out / "metrics.txt").read_text() if (out / "metrics.txt").exists() else ""
    led = ledger(metrics)
    report = {}
    for cam in sorted(stages):
        s = stages[cam]
        origin = "parser" if s.get("parser") else "depay"
        par = s.get(origin, [])
        par_pts = [r["pts"] for r in par if r["pts"] >= 0]
        seen = set(par_pts)
        dec_pts = [r["pts"] for r in s.get("decoded", [])]
        proc = processed.get(cam, [])
        report[cam] = {
            "parser": {
                "origin": origin,
                "buffers": len(par),
                "no_pts": sum(1 for r in par if r["pts"] < 0),
                "repeated_pts": len(par_pts) - len(seen),
                "backwards": sum(1 for a, b in itertools.pairwise(par_pts) if b < a),
                "gap_rule_lost": gap_lost(par_pts),
                # frame numbers in the span with no frame, less the frames that came without a number: what
                # really never arrived (a reconnect's outage included, which the ledger does not count as lost)
                "never_arrived": never_arrived(par_pts, sum(1 for r in par if r["pts"] < 0)),
            },
            "decoded": {
                "frames": len(dec_pts),
                "no_pts": sum(1 for p in dec_pts if p < 0),
                "pts_not_from_parser": sum(1 for p in dec_pts if p >= 0 and p not in seen),
            },
            "processed": {
                "frames": len(proc),
                "repeated_pts": len(proc) - len(set(proc)),
                "pts_not_from_parser": sum(1 for p in proc if p not in seen),
            },
            "ledger": led.get(cam, {}),
            "replayed": replay(par),
        }
    # what each camera really lost: frames short of an untouched camera over the same window (the schedule in
    # ds_ledger_probe.sh leaves cam01 alone; all cameras play the same clips at the same rate)
    ref = report.get("cam01", {}).get("parser", {}).get("buffers")
    if ref is not None:
        for r in report.values():
            r["short_of_cam01"] = ref - r["parser"]["buffers"]
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
