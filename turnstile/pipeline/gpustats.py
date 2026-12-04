"""GPU utilisation during a run, from NVML: SM busy %, NVDEC busy %, memory used.

Sampled once a second in a background thread so a sweep point records what the GPU did while it
was measured, next to the frame ledger's numbers. Without an NVIDIA GPU (or without nvidia-ml-py)
the sampler records nothing and runs report None, as on the Mac.

The GPU may also drive a desktop: measure the idle level first (`turnstile gpu-idle`) and report it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

log = logging.getLogger("turnstile.gpustats")

Reading = tuple[float, float, float]  # SM %, NVDEC %, memory used MB


def nvml_reader(index: int = 0) -> Callable[[], Reading] | None:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
    except pynvml.NVMLError as e:
        log.info("no NVML device: %s", e)
        return None

    def read() -> Reading:
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        dec, _period_us = pynvml.nvmlDeviceGetDecoderUtilization(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        return float(util.gpu), float(dec), mem.used / 2**20

    return read


class GpuSampler(threading.Thread):
    def __init__(self, read: Callable[[], Reading] | None, interval_s: float = 1.0):
        super().__init__(name="gpu-sampler", daemon=True)
        self.read, self.interval = read, interval_s
        self.samples: list[Reading] = []
        self.lock = threading.Lock()
        self._halt = threading.Event()  # not `_stop`: threading.Thread uses that name internally

    @classmethod
    def start_default(cls, interval_s: float = 1.0) -> GpuSampler:
        s = cls(nvml_reader(), interval_s)
        s.start()
        return s

    def run(self) -> None:
        if self.read is None:
            return
        while not self._halt.wait(self.interval):
            try:
                r = self.read()
            except Exception as e:  # a failed sample is a gap, not a crashed run
                log.warning("GPU sample failed: %s", e)
                continue
            with self.lock:
                self.samples.append(r)

    def reset(self) -> None:
        with self.lock:
            self.samples.clear()

    def summary(self) -> dict[str, float | None]:
        with self.lock:
            s = list(self.samples)
        if not s:
            return {"gpu_pct_avg": None, "nvdec_pct_avg": None, "gpu_mem_mb_max": None}
        return {
            "gpu_pct_avg": round(sum(r[0] for r in s) / len(s), 1),
            "nvdec_pct_avg": round(sum(r[1] for r in s) / len(s), 1),
            "gpu_mem_mb_max": round(max(r[2] for r in s)),
        }

    def stop(self) -> None:
        self._halt.set()
