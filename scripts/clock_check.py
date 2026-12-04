"""Check that this WSL VM's clock runs at the host's rate before trusting any fps or latency number.

    python3 scripts/clock_check.py [SECONDS]      # prints the ratio and exits 1 if it is off by more than 0.5%
    python3 scripts/clock_check.py --tick         # the kernel's tick and frequency offset (adjtimex)
    sudo python3 scripts/clock_check.py --reset-tick

WSL's CLOCK_MONOTONIC can run at the wrong rate for a whole VM boot: on this machine one boot ran at
0.9167 of the Windows host's QPC (every 'second' 8.3% long), and the wall clock was stepped forward
~2.9 s every ~32 s to catch up. Rates, latencies and replay pacing all inherit it. `wsl --shutdown`
fixed it for a few minutes; the cause was systemd-timesyncd and WSL's own time sync both steering the
clock, which drove the kernel tick to 9171 (of 10000) about 190 s after boot. Disabling timesyncd fixed it
(docs/gpu-4070.md). The host's QPC is read through powershell.exe; its midpoint is used.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import sys
import time
from pathlib import Path

PS = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


class Timex(ctypes.Structure):
    """struct timex from <sys/timex.h> (64-bit Linux)."""

    _fields_ = [
        ("modes", ctypes.c_uint),
        ("offset", ctypes.c_long),
        ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long),
        ("esterror", ctypes.c_long),
        ("status", ctypes.c_int),
        ("constant", ctypes.c_long),
        ("precision", ctypes.c_long),
        ("tolerance", ctypes.c_long),
        ("tv_sec", ctypes.c_long),
        ("tv_usec", ctypes.c_long),
        ("tick", ctypes.c_long),
        ("ppsfreq", ctypes.c_long),
        ("jitter", ctypes.c_long),
        ("shift", ctypes.c_int),
        ("stabil", ctypes.c_long),
        ("jitcnt", ctypes.c_long),
        ("calcnt", ctypes.c_long),
        ("errcnt", ctypes.c_long),
        ("stbcnt", ctypes.c_long),
        ("tai", ctypes.c_int),
        ("pad", ctypes.c_int * 11),
    ]


ADJ_FREQUENCY, ADJ_TICK = 0x0002, 0x4000


def adjtimex(modes: int = 0, tick: int = 0, freq: int = 0) -> Timex:
    t = Timex(modes=modes, tick=tick, freq=freq)
    if ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True).adjtimex(ctypes.byref(t)) < 0:
        raise OSError(ctypes.get_errno(), "adjtimex failed (setting needs root)")
    return t


def host_seconds() -> tuple[float, float]:
    """(this VM's monotonic time at the call's midpoint, the Windows host's QPC time in seconds)."""
    env = dict(os.environ)
    if not Path(env.get("WSL_INTEROP", "")).exists():
        # a tmux session outlives the wsl.exe call that started it, and that call's interop socket with it
        env["WSL_INTEROP"] = "/run/WSL/1_interop"
    m0 = time.monotonic()
    out = subprocess.check_output(
        [PS, "-NoProfile", "-c", "[Diagnostics.Stopwatch]::GetTimestamp(); [Diagnostics.Stopwatch]::Frequency"],
        text=True,
        env=env,
    ).split()
    m1 = time.monotonic()
    return (m0 + m1) / 2, int(out[0]) / int(out[1])


def main() -> None:
    if sys.argv[1:] == ["--reset-tick"]:
        adjtimex(ADJ_TICK | ADJ_FREQUENCY, tick=10000, freq=0)
    if sys.argv[1:] in (["--tick"], ["--reset-tick"]):
        t = adjtimex()
        print(f"tick {t.tick} (nominal 10000), frequency offset {t.freq / 65536:.1f} ppm")
        return
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    a = host_seconds()
    time.sleep(secs)
    b = host_seconds()
    ratio = (b[0] - a[0]) / (b[1] - a[1])
    print(f"vm monotonic {b[0] - a[0]:.3f} s, host QPC {b[1] - a[1]:.3f} s, ratio {ratio:.4f}")
    sys.exit(0 if abs(ratio - 1) < 0.005 else 1)


if __name__ == "__main__":
    main()
