"""Summarise one profile set in results/profiles/NAME*: py-spy (all threads + GIL holder), pidstat, nsys sqlite.

"GPU busy" is the union of kernel and memcpy intervals over the span from the first to the last of them
(the "window"), which is shorter than the capture if the GPU went quiet.

usage: python scripts/analyze_profile.py results/profiles NAME   -> prints and writes NAME-summary.txt
"""

import collections
import contextlib
import csv
import pathlib
import re
import sqlite3
import sys

P = pathlib.Path(sys.argv[1])
name = sys.argv[2]
out = []


def say(s=""):
    out.append(s)


def pyspy(path, title, n=14):
    if not path.exists():
        say(f"{title}: missing")
        return
    self_t = collections.Counter()
    incl = collections.Counter()
    total = 0
    for line in path.read_text().splitlines():
        stack, _, cnt = line.rpartition(" ")
        if not cnt.isdigit():
            continue
        c = int(cnt)
        total += c
        frames = stack.split(";")
        self_t[re.sub(r" \(.*", "", frames[-1])] += c
        seen = set()
        for f in frames:
            key = re.sub(r":\d+\)", ")", f)
            if key not in seen:
                incl[key] += c
                seen.add(key)
    say(f"## {title}: {total} samples")
    say("self time (leaf frame):")
    for k, v in self_t.most_common(n):
        say(f"  {100 * v / total:5.1f}%  {k}")
    say("inclusive (any frame on the stack), turnstile/ultralytics/torch/av functions:")
    shown = 0
    for k, v in incl.most_common(400):
        if any(m in k for m in ("turnstile", "ultralytics", "torch", "av/", "naive", "ingest", "cuda_ingest")):
            say(f"  {100 * v / total:5.1f}%  {k}")
            shown += 1
            if shown >= n:
                break
    say()


pyspy(P / f"{name}-pyspy-all.txt", "py-spy, all threads (non-idle)")
pyspy(P / f"{name}-pyspy-gil.txt", "py-spy --gil (the thread holding the GIL)")

pid = P / f"{name}-pidstat.txt"
if pid.exists():
    per = collections.defaultdict(list)
    for line in pid.read_text().splitlines():
        parts = line.split()
        # time UID TGID TID %usr %system %guest %wait %CPU CPU Command
        if len(parts) >= 11 and parts[3].isdigit() and parts[2] == "-":
            with contextlib.suppress(ValueError):
                per[(parts[3], parts[-1])].append(float(parts[8]))
    rows = sorted(((sum(v) / len(v), tid, cmd) for (tid, cmd), v in per.items()), reverse=True)
    say(f"## pidstat -t: {len(rows)} threads; total {sum(r[0] for r in rows):.0f}% CPU")
    for avg, tid, cmd in rows[:12]:
        say(f"  {avg:6.1f}%  tid {tid}  {cmd}")
    say()

db = P / f"{name}.sqlite"
if db.exists():
    con = sqlite3.connect(db)
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}

    def span(table):
        if table not in tables:
            return []
        return con.execute(f"select start, end from {table} order by start").fetchall()

    k = span("CUPTI_ACTIVITY_KIND_KERNEL")
    m = span("CUPTI_ACTIVITY_KIND_MEMCPY")
    allspans = sorted(k + m)
    if allspans:
        t0 = min(s for s, _ in allspans)
        t1 = max(e for _, e in allspans)
        busy, cur_s, cur_e = 0, None, None
        for s, e in allspans:
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        busy += cur_e - cur_s
        win = (t1 - t0) / 1e9
        say(f"## nsys: window {win:.1f} s; GPU busy (kernel or memcpy running) {100 * busy / (t1 - t0):.1f}%")
        say(f"  kernels {len(k)} ({len(k) / win:.0f}/s), memcpys {len(m)} ({len(m) / win:.0f}/s)")
        if k:
            ksum = sum(e - s for s, e in k) / 1e9
            say(f"  kernel time {ksum:.2f} s, mean kernel {1e6 * ksum / len(k):.1f} us")
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            q = "select copyKind, count(*), sum(bytes), sum(end - start) from CUPTI_ACTIVITY_KIND_MEMCPY"
            q += " group by copyKind"
            for kind, n, b, t in con.execute(q):
                label = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}.get(kind, str(kind))
                say(f"  memcpy {label}: {n} copies, {b / 1e6 / win:.0f} MB/s, {t / 1e9:.2f} s busy")
    say()
    for rep in ("cuda_api_sum",):
        f = P / f"{name}_{rep}.csv"
        if f.exists():
            say(f"## nsys {rep} (top 8 by time)")
            rows = list(csv.DictReader(f.open()))
            for r in rows[:8]:
                say(f"  {r.get('Time (%)', '?'):>6}%  {r.get('Num Calls', '?'):>8} calls  {r.get('Name', '?')}")
            say()
text = "\n".join(out)
(P / f"{name}-summary.txt").write_text(text + "\n")
print(text)
