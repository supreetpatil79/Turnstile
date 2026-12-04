import time

from turnstile.pipeline.gpustats import GpuSampler


def _wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)


def test_summary_averages_utilisation_and_keeps_peak_memory():
    readings = iter([(10.0, 40.0, 900.0), (30.0, 60.0, 1200.0), (20.0, 50.0, 1000.0)])
    s = GpuSampler(lambda: next(readings, (20.0, 50.0, 1000.0)), interval_s=0.001)
    s.start()
    _wait_for(lambda: len(s.samples) >= 3)
    s.stop()
    s.join(1)
    first3 = s.samples[:3]
    assert first3 == [(10.0, 40.0, 900.0), (30.0, 60.0, 1200.0), (20.0, 50.0, 1000.0)]
    assert s.summary()["gpu_mem_mb_max"] == 1200


def test_reset_drops_warmup_samples():
    s = GpuSampler(lambda: (99.0, 99.0, 1.0), interval_s=0.001)
    s.start()
    _wait_for(lambda: len(s.samples) >= 2)
    s.read = lambda: (10.0, 20.0, 1.0)
    time.sleep(0.01)
    s.reset()
    _wait_for(lambda: len(s.samples) >= 2)
    s.stop()
    s.join(1)
    assert s.summary()["gpu_pct_avg"] == 10.0
    assert s.summary()["nvdec_pct_avg"] == 20.0


def test_no_gpu_reports_none_and_a_failing_read_is_a_gap():
    s = GpuSampler(None, interval_s=0.001)
    s.start()
    s.join(1)
    assert s.summary() == {"gpu_pct_avg": None, "nvdec_pct_avg": None, "gpu_mem_mb_max": None}

    def boom():
        raise RuntimeError("NVML went away")

    f = GpuSampler(boom, interval_s=0.001)
    f.start()
    time.sleep(0.02)
    f.stop()
    f.join(1)
    assert f.summary()["gpu_pct_avg"] is None
