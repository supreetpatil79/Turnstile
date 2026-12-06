"""Charts of a DeepStream soak against wall-clock time (UTC): memory, p99 latency, GPU temperature, and the fault
schedule lined up with lost frames, and the numbers behind them. Reads only files the soak and its loggers wrote;
needs matplotlib.

    python scripts/soak_charts.py --run results/soak/soak-72h-30cam --ps results/soak72-ps.jsonl \
        --gpu results/soak72-gpu.csv --clock results/soak72-clock.txt --out docs/img/soak-72h

writes <out>-memory.png, <out>-p99.png, <out>-gpu-temp.png and <out>-faults-loss.png, and prints the soak's report,
memory per 6-hour block and per process group, memory steps against throttles on all cameras, each loss outside a
fault window with the fault before it, the GPU's temperature and the clock checks.
"""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from turnstile.soak import LOSS_KEYS, WARMUP_S, summarize

# reference palette (light surface): categorical slots in fixed order, text and grid inks
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
FAULTS = ["down", "reboot", "stall", "bandwidth", "latency"]
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def utc(wall: float | np.ndarray):
    return np.array(wall, dtype="datetime64[ms]") if np.ndim(wall) else datetime.fromtimestamp(wall, UTC)


def dt64(walls) -> np.ndarray:
    return (np.asarray(walls, dtype=float) * 1000).astype("datetime64[ms]")


def time_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18], tz=UTC))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M", tz=UTC))
    ax.set_xlabel("UTC")


def title(fig, head: str, sub: str) -> None:
    fig.text(0.01, 0.97, head, ha="left", va="top", fontsize=13, weight="bold", color=TEXT)
    fig.text(0.01, 0.915, sub, ha="left", va="top", fontsize=10, color=TEXT2)


def load(run: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(x) for x in (run / "snapshots.jsonl").read_text().splitlines() if x.strip()]
    events = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines() if x.strip()]
    return rows, events


HARD_MBPS = 0.3  # a throttle on every camera at once below this: the memory steps follow these


def all_camera_throttles(ax, events: list[dict]) -> list[Line2D]:
    """Mark each throttle on all cameras at once along the top of the plot, hard ones filled with a guide line;
    the throttles last 14-110 s, too short to show as spans on a 72-hour axis."""
    for e in events:
        if e.get("event") == "fault_start" and e["fault"] == "bandwidth" and e["cams"] == "*":
            x = dt64([e["wall"]])[0]
            hard = e["mbps"] < HARD_MBPS
            if hard:
                ax.axvline(x, color=SLOT[1], lw=0.8, alpha=0.5, zorder=0)
            ax.plot(
                x, 1.0, "v", transform=ax.get_xaxis_transform(), ms=8, clip_on=False,
                color=SLOT[1] if hard else SURFACE, mec=SLOT[1] if hard else TEXT2, mew=1.2,
            )  # fmt: skip
    return [
        Line2D(
            [], [], ls="", marker="v", ms=8, color=SLOT[1], label=f"throttle on all 30 cameras < {HARD_MBPS} Mbit/s"
        ),
        Line2D([], [], ls="", marker="v", ms=8, color=SURFACE, mec=TEXT2, label="milder throttle on all 30 cameras"),
    ]


def memory(rows: list[dict], events: list[dict], ps_path: Path | None, out: Path) -> None:
    w = dt64([r["wall"] for r in rows])
    rss = np.array([r["rss_mb"] for r in rows])
    t = np.array([r["t"] for r in rows]) / 3600
    k = t > 600 / 3600
    slope = np.polyfit(t[k], rss[k], 1)[0]
    groups = {"camera_emulators": "30 camera emulators", "mediamtx": "mediamtx", "turnstile_soak_and_relay": "relay"}
    ps = [json.loads(x) for x in ps_path.read_text().splitlines() if x.strip()] if ps_path else []
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    marks = all_camera_throttles(a, events)
    a.plot(w, rss, color=SLOT[0], lw=2)
    a.set_ylabel("DeepStream app RSS (MB)")
    a.annotate(f"{rss[-1]:,.0f} MB", (w[-1], rss[-1]), xytext=(6, 0), textcoords="offset points", va="center")
    a.legend(handles=marks, loc="lower right", frameon=False, fontsize=9)
    for i, (g, name) in enumerate(groups.items(), start=1):
        pts = [(p["wall"], p["groups"][g]["rss_mb"]) for p in ps if g in p["groups"]]
        if not pts:
            continue
        x, y = np.array(pts).T
        b.plot(dt64(x), y, color=SLOT[i], lw=2, label=name)
        nudge = {"mediamtx": 7, "relay": -7}.get(name, 0)
        b.annotate(name, (dt64(x)[-1], y[-1]), xytext=(6, nudge), textcoords="offset points", va="center", color=TEXT)
    b.set_ylabel("RSS (MB)")
    if ps:
        b.legend(loc="center left", frameon=False)
    time_axis(b)
    title(
        fig,
        "Memory over the soak",
        f"DeepStream app {rss[k][0]:,.0f} → {rss[-1]:,.0f} MB after the first 10 min, {slope:.0f} MB/h on average; "
        "below, the other processes of the test bench",
    )
    fig.tight_layout(rect=(0, 0, 0.93, 0.89))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def p99(rows: list[dict], out: Path) -> None:
    rows = [r for r in rows if r["t"] >= WARMUP_S]  # the pipeline is still connecting: no frames, p99 0
    w = dt64([r["wall"] for r in rows])
    p = np.array([r["p99_ms"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(w, p, color=SLOT[0], lw=1.2)
    i = int(p.argmax())
    ax.annotate(f"max {p[i]:.0f} ms", (w[i], p[i]), xytext=(8, -2), textcoords="offset points", va="top")
    ax.set_ylabel("p99 latency (ms), last 2,000 frames")
    ax.set_ylim(0, max(100, p.max() * 1.1))
    time_axis(ax)
    title(
        fig,
        "p99 latency, muxer to analytics",
        f"median of the 10 s samples {np.median(p):.1f} ms; above 100 ms in {(p > 100).sum()} of {len(p):,} samples",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def read_gpu(gpu_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    """(unix time, temperature C) from an nvidia-smi --format=csv log; lines that do not parse are skipped."""
    with gpu_csv.open() as f:
        r = csv.reader(f, skipinitialspace=True)
        head = next(r)
        ti = next(i for i, h in enumerate(head) if h.startswith("temperature.gpu"))
        pts = []
        for row in r:
            try:
                pts.append(
                    (datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=UTC).timestamp(), float(row[ti]))
                )
            except (ValueError, IndexError):
                continue
    x, y = np.array(pts).T
    return x, y


def gpu_temp(gpu_csv: Path, out: Path) -> None:
    x, y = read_gpu(gpu_csv)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dt64(x), y, color=SLOT[0], lw=1.2)
    for c, name in ((75, "warning 75 °C"), (85, "guard stops the soak: 85 °C for 5 min")):
        ax.axhline(c, color=TEXT2, lw=1, ls="--")
        ax.annotate(name, (dt64(x)[0], c), xytext=(4, 3), textcoords="offset points", color=TEXT2, fontsize=9)
    ax.set_ylim(30, 90)
    ax.set_ylabel("GPU temperature (°C)")
    time_axis(ax)
    i = int(y.argmax())
    title(
        fig,
        "GPU temperature",
        f"nvidia-smi every 60 s, {len(y):,} readings; max {y[i]:.1f} °C at {utc(x[i]):%d %b %H:%M} UTC",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def faults_loss(run: Path, rows: list[dict], events: list[dict], out: Path, bin_s: float = 600) -> None:
    rep = summarize(run)
    t = np.array([r["t"] for r in rows])
    wall = np.array([r["wall"] for r in rows])
    lost = np.array([sum(c[k] for c in r["cams"].values() for k in LOSS_KEYS) for r in rows])
    edges = np.arange(t[0], t[-1] + bin_s, bin_s)
    at = np.searchsorted(t, edges).clip(0, len(t) - 1)
    per_bin = np.diff(lost[at])
    mid_wall = np.interp(edges[:-1] + bin_s / 2, t, wall)
    fig, (a, u, b) = plt.subplots(3, 1, figsize=(11, 7.4), sharex=True, gridspec_kw={"height_ratios": [2, 0.5, 2]})
    a.bar(dt64(mid_wall), per_bin, width=bin_s / 86400 * 0.9, color=SLOT[0])
    a.set_ylabel(f"lost inside a fault\nwindow, per {bin_s / 60:.0f} min")
    # loss outside any fault window: a few frames against thousands, so a strip of its own, grouped per half hour
    groups: list[dict] = []
    for x in sorted(rep.get("unexplained_intervals", []), key=lambda x: x["t"][0]):
        if groups and x["t"][0] - groups[-1]["t"] < 1800:
            groups[-1]["frames"] += x["frames"]
            groups[-1]["cams"].add(x["cam"])
        else:
            groups.append({"t": x["t"][0], "frames": x["frames"], "cams": {x["cam"]}})
    span_s = wall[-1] - wall[0]
    prev, lane = -1e18, 0
    for g in groups:
        lane = 1 - lane if g["t"] - prev < span_s / 12 else 0  # labels this close would overlap: alternate lanes
        prev = g["t"]
        wx = dt64([np.interp(g["t"], t, wall)])[0]
        y = 0.45 if lane == 0 else -0.45
        u.plot(wx, y, "o", ms=8, color=SLOT[1], mec=SURFACE, mew=2)
        n = len(g["cams"])
        label = f"{g['frames']}, {n} cameras" if n > 1 else f"{g['frames']}, {next(iter(g['cams']))}"
        u.annotate(label, (wx, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5)
    u.set_yticks([0], ["lost outside\nany fault"])
    u.set_ylim(-1, 1)
    u.grid(axis="y", visible=False)
    starts = [e for e in events if e.get("event") == "fault_start"]
    for row, f in enumerate(FAULTS):
        for e in (e for e in starts if e["fault"] == f):
            allc = e["cams"] == "*"
            b.barh(
                row,
                e["for"] / 86400,
                left=dt64([e["wall"]])[0],
                height=0.8 if allc else 0.4,
                color=SLOT[0] if allc else TEXT2,
                linewidth=0,
            )
    b.set_yticks(range(len(FAULTS)), FAULTS)
    b.set_ylim(-0.6, len(FAULTS) - 0.4)
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.legend(
        handles=[Patch(color=SLOT[0], label="all 30 cameras"), Patch(color=TEXT2, label="some cameras")],
        loc="lower right",
        frameon=False,
        fontsize=9,
        ncols=2,
        bbox_to_anchor=(1, 1.0),
    )
    time_axis(b)
    fr = rep["frames"]
    lost_total = sum(fr[k] for k in LOSS_KEYS)
    title(
        fig,
        "Faults and lost frames",
        f"{len(starts)} faults; {lost_total:,} of {fr['received']:,} frames lost, "
        f"{rep['unexplained_loss_frames']} of them outside a fault window (25 s tail); restarts {rep['restarts']}",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def stamp(wall: float) -> str:
    return f"{utc(wall):%d %b %H:%M:%S} UTC"


def summary(
    run: Path, rows: list[dict], events: list[dict], ps_path: Path | None, gpu_csv: Path | None, clock: Path | None
):
    """The numbers behind the charts, printed: the soak's own report, memory per 6-hour block and per process group,
    memory steps against all-camera throttles, each loss outside a fault window with the fault before it, GPU
    temperature and the clock checks."""
    rep = summarize(run)
    fr = rep["frames"]
    span = f"{stamp(rows[0]['wall'])} to {stamp(rows[-1]['wall'])}"
    print(f"run {run}: {span}, {rep['duration_h']} h, {len(rows):,} samples")
    print(f"  pipeline process start times seen: {sorted({r['start_time'] for r in rows})}; restarts {rep['restarts']}")
    print(
        f"  faults {len([e for e in events if e.get('event') == 'fault_start'])} fired, reconnects {fr['reconnects']}"
    )
    lost = sum(fr[k] for k in LOSS_KEYS)
    print(f"  received {fr['received']:,}, processed {fr['processed']:,} ({rep['processed_pct']}%), lost {lost:,}")
    print(f"  loss by fault {rep['loss_by_fault']}")
    print(f"  start-up loss {rep['startup_loss_frames']}, unexplained {rep['unexplained_loss_frames']}")
    print(f"  threads {rep['threads']}, fds {rep['fds']}, unreachable samples {rep['pipeline_unreachable_samples']}")
    p = np.array([r["p99_ms"] for r in rows if r["t"] >= WARMUP_S])
    print(f"  p99: median {np.median(p):.1f} ms, max {p.max():.1f} ms, over 100 ms in {(p > 100).sum()} of {len(p):,}")
    t = np.array([r["t"] for r in rows])
    rss = np.array([r["rss_mb"] for r in rows])
    k = t >= 600
    fit = np.polyfit(t[k] / 3600, rss[k], 1)[0]
    print(f"memory: {rss[k][0]:,.0f} -> {rss[-1]:,.0f} MB after 10 min, fit {fit:.1f} MB/h")
    for a in range(0, int(t[-1] / 3600) + 1, 6):
        m = k & (t >= a * 3600) & (t < (a + 6) * 3600)
        if m.sum() > 60:
            fit = np.polyfit(t[m] / 3600, rss[m], 1)[0]
            print(f"  hours {a:2d}-{a + 6:<2d}: {rss[m][0]:,.0f} -> {rss[m][-1]:,.0f} MB, fit {fit:6.1f} MB/h")
    if ps_path:
        ps = [json.loads(x) for x in ps_path.read_text().splitlines() if x.strip()]
        for g in sorted({g for q in ps for g in q["groups"]}):
            v = np.array([(q["wall"], q["groups"][g]["rss_mb"]) for q in ps if g in q["groups"]])
            if len(v) >= 3:
                fit = np.polyfit((v[:, 0] - v[0, 0]) / 3600, v[:, 1], 1)[0]
                print(f"  {g:26s} {v[0, 1]:8.1f} -> {v[-1, 1]:8.1f} MB, fit {fit:6.2f} MB/h ({len(v)} samples)")
    # a step: the median of the next 2 minutes over the median of the 2 minutes before, by more than 25 MB
    steps, i = [], 12
    while i < len(rows) - 12:
        d = np.median(rss[i : i + 12]) - np.median(rss[i - 12 : i])
        if t[i] >= 600 and d > 25:
            steps.append((t[i], d))
            i += 24
        else:
            i += 1
    thr = [e for e in events if e.get("event") == "fault_start" and e["fault"] == "bandwidth" and e["cams"] == "*"]
    near = lambda e: [s for s in steps if e["at"] - 120 <= s[0] <= e["at"] + e["for"] + 180]  # noqa: E731
    print(f"memory steps over 25 MB in 2 min: {len(steps)}, {sum(d for _, d in steps):.0f} MB in all")
    for e in thr:
        mb = [round(d) for _, d in near(e)]
        print(f"  throttle on all cameras {stamp(e['wall'])}, {e['for']:.0f} s at {e['mbps']} Mbit/s: step {mb}")
    lone = [s for s in steps if not any(s in near(e) for e in thr)]
    w0 = rows[0]["wall"] - rows[0]["t"]
    print(f"  steps with no all-camera throttle near: {[(stamp(w0 + s), round(d)) for s, d in lone]}")
    print("loss outside a fault window, with the last fault on that camera before it:")
    starts = [e for e in events if e.get("event") == "fault_start"]
    for u in rep.get("unexplained_intervals", []):
        before = [e for e in starts if (e["cams"] == "*" or u["cam"] in e["cams"]) and e["at"] < u["t"][0]]
        f = max(before, key=lambda e: e["at"]) if before else None
        gap = "none"
        if f:
            end = f["at"] + f["for"]
            gap = f"{f['fault']} for {f['for']:.1f} s, ended {u['t'][0] - end:.0f}-{u['t'][1] - end:.0f} s before"
        print(f"  {u['cam']} {u['frames']} frames, booked t {u['t'][0]:.0f}-{u['t'][1]:.0f} s; {gap}")
    if gpu_csv:
        x, y = read_gpu(gpu_csv)
        print(f"GPU temperature: {len(y):,} readings {stamp(x[0])} to {stamp(x[-1])}")
        print(f"  max {y.max():.1f} C at {stamp(x[y.argmax()])}")
    if clock:
        ratios = [float(x.rsplit("ratio", 1)[1]) for x in clock.read_text().splitlines() if "ratio" in x]
        if ratios:
            print(f"clock checks: {len(ratios)}, VM/host ratio {min(ratios):.4f} to {max(ratios):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="soak output dir (snapshots.jsonl, events.jsonl)")
    ap.add_argument("--ps", type=Path, help="per-process-group RSS samples (jsonl)")
    ap.add_argument("--gpu", type=Path, help="nvidia-smi CSV with a temperature.gpu column")
    ap.add_argument("--clock", type=Path, help="clock check log (lines with 'ratio R')")
    ap.add_argument("--out", type=Path, required=True, help="output prefix, e.g. docs/img/soak-72h")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows, events = load(a.run)
    summary(a.run, rows, events, a.ps, a.gpu, a.clock)
    memory(rows, events, a.ps, Path(f"{a.out}-memory.png"))
    p99(rows, Path(f"{a.out}-p99.png"))
    if a.gpu:
        gpu_temp(a.gpu, Path(f"{a.out}-gpu-temp.png"))
    faults_loss(a.run, rows, events, Path(f"{a.out}-faults-loss.png"))
    print("wrote", *(f"{a.out}-{n}.png" for n in ("memory", "p99", "gpu-temp", "faults-loss")))


if __name__ == "__main__":
    main()
