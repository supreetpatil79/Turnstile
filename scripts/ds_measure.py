"""Measure a running DeepStream pipeline from the outside: ledger, latency, GPU, NVDEC, CPU, memory, threads.

    python scripts/ds_measure.py --container floorsense-pipeline-1 --warmup 60 --duration 300 --out results/ds/NAME

Scrapes the app's :9108 metrics at the end of the warm-up and at the end of the window and reports the
difference, so start-up (engine load, RTSP sessions, the first GOP) is not counted. Alongside: the p99
gauge every 5 s, `nvidia-smi dmon` (SM and NVDEC %, once a second), and the container's main process CPU
time from /proc (all of its threads, GStreamer's included). Writes summary.json and samples.jsonl.

Intervals use the monotonic clock, not the wall clock: WSL steps its wall clock by seconds at a time. The
window is also timed against the Windows host's QPC (scripts/clock_check.py) and the ratio is reported as
vm_clock_ratio; anything but ~1.000 means the VM's clock ran at the wrong rate and the run is void.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from clock_check import host_seconds

OUTCOMES = ("processed", "skipped", "dropped_queue", "dropped_stale", "lost_upstream")


def scrape(url: str) -> dict:
    text = urllib.request.urlopen(url, timeout=5).read().decode()
    out: dict = {"cams": {}, "gauges": {}}
    for line in text.splitlines():
        m = re.match(r'turnstile_frames_total\{cam="(\w+)",outcome="(\w+)"\} (\S+)', line)
        if m:
            out["cams"].setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
            continue
        m = re.match(r'turnstile_(received_frames|reconnects)_total\{cam="(\w+)"\} (\S+)', line)
        if m:
            out["cams"].setdefault(m.group(2), {})[m.group(1)] = float(m.group(3))
            continue
        m = re.match(
            r"(turnstile_latency_p99_ms|process_threads|process_resident_memory_bytes|process_open_fds) (\S+)", line
        )
        if m:
            out["gauges"][m.group(1)] = float(m.group(2))
    return out


def totals(s: dict) -> dict:
    keys = (*OUTCOMES, "received_frames", "reconnects")
    return {k: sum(c.get(k, 0.0) for c in s["cams"].values()) for k in keys}


def cpu_seconds(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / 100.0  # utime + stime, in clock ticks of 1/100 s


def container_pid(name: str) -> int:
    return int(subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", name], text=True).strip())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default="http://localhost:9108/metrics")
    ap.add_argument("--container", default="floorsense-pipeline-1")
    ap.add_argument("--warmup", type=float, default=60)
    ap.add_argument("--duration", type=float, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--no-dmon", action="store_true", help="skip nvidia-smi dmon (no GPU / NVDEC numbers)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # wait for the first processed frame (engine load, RTSP sessions), then the warm-up
    t_wait = time.monotonic()
    while True:
        try:
            if totals(scrape(args.metrics))["processed"] > 0:
                break
        except OSError:
            pass
        if time.monotonic() - t_wait > 900:
            raise SystemExit("no processed frame after 900 s")
        time.sleep(2)
    time.sleep(args.warmup)

    pid = container_pid(args.container)
    dmon = None
    if not args.no_dmon:
        dmon = subprocess.Popen(
            ["nvidia-smi", "dmon", "-s", "u", "-d", "1"], stdout=subprocess.PIPE, text=True, bufsize=1
        )
    a, cpu_a, t_a = scrape(args.metrics), cpu_seconds(pid), time.monotonic()
    host_a = host_seconds()
    samples = []
    with (out / "samples.jsonl").open("w") as f:
        while time.monotonic() - t_a < args.duration:
            time.sleep(5)
            s = scrape(args.metrics)
            row = {"t": round(time.monotonic() - t_a, 1), **s["gauges"], **totals(s)}
            samples.append(row)
            f.write(json.dumps(row) + "\n")
    b, cpu_b, t_b = scrape(args.metrics), cpu_seconds(pid), time.monotonic()
    host_b = host_seconds()
    sm: list[float] = []
    dec: list[float] = []
    if dmon is not None:
        dmon.terminate()
    for line in dmon.stdout if dmon is not None and dmon.stdout else []:
        parts = line.split()
        if parts and parts[0].isdigit() and len(parts) >= 5:
            sm.append(float(parts[1]))
            dec.append(float(parts[4]))  # columns: gpu sm mem enc dec ...

    dt = t_b - t_a
    ta, tb = totals(a), totals(b)
    d = {k: tb[k] - ta[k] for k in tb}
    cams = len(b["cams"])
    accounted = sum(d[k] for k in OUTCOMES)
    lost_by_cam = {
        c: b["cams"][c].get("lost_upstream", 0) - a["cams"].get(c, {}).get("lost_upstream", 0) for c in b["cams"]
    }
    p99s = [r["turnstile_latency_p99_ms"] for r in samples if r.get("turnstile_latency_p99_ms")]
    summary = {
        "label": args.label,
        "cams": cams,
        "window_s": round(dt, 1),
        "vm_clock_ratio": round((host_b[0] - host_a[0]) / (host_b[1] - host_a[1]), 4),
        "received_fps": round(d["received_frames"] / dt, 1),
        "received_fps_per_cam": round(d["received_frames"] / dt / max(1, cams), 2),
        "detector_fps": round(d["processed"] / dt, 1),
        "detector_fps_per_cam": round(d["processed"] / dt / max(1, cams), 2),
        "frames": {k: int(d[k]) for k in (*OUTCOMES, "received_frames", "reconnects")},
        "accounted_minus_received": int(accounted - d["received_frames"]),
        "lost_upstream_cams": sorted(c for c, n in lost_by_cam.items() if n > 0),
        "p99_ms_median_of_samples": round(statistics.median(p99s), 1) if p99s else None,
        "p99_ms_max_of_samples": round(max(p99s), 1) if p99s else None,
        "gpu_sm_pct_avg": round(statistics.mean(sm), 1) if sm else None,
        "nvdec_pct_avg": round(statistics.mean(dec), 1) if dec else None,
        "cpu_cores": round((cpu_b - cpu_a) / dt, 2),
        "rss_mb_start": round(a["gauges"].get("process_resident_memory_bytes", 0) / 2**20),
        "rss_mb_end": round(b["gauges"].get("process_resident_memory_bytes", 0) / 2**20),
        "threads_start": a["gauges"].get("process_threads"),
        "threads_end": b["gauges"].get("process_threads"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
