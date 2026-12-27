# Changelog

## Unreleased

- Results on an RTX 4070 (docs/findings.md section 8): the fix ladder from a naive pipeline to 30 streams, re-run from each stage's own commit (`scripts/ladder.sh`); decode and TensorRT benches (`scripts/bench_4070.sh`); DeepStream on 30 camera substreams.
- `scripts/clock_check.py`: refuses to measure on a WSL2 guest clock that runs off the host's rate.
- DeepStream app: `--play-once`, `--realtime` (paced per camera before the muxer), `--box-log` and `--det-log` for scoring file runs; RTSP reconnects counted; a camera held awake while its tracker holds someone.
- Fixed in the DeepStream app: engine rebuilt on every start, segfault on the first RTSP reconnect, libproxy abort with 30 cameras, every RTSP frame counted twice, a 2 s RTSP watchdog.
- MOT17 accuracy of the DeepStream pipeline with TrackEval (`scripts/mot17_prepare.py`, `mot17_run.sh`, `mot_score.py`).
- Fixed in the DeepStream app: one camera reconnecting cost every other camera frames, because nvurisrcbin drops what a pipeline stall leaves in the jitter buffer (`drop-on-latency` is now off; `--drop-on-latency 1` restores it for A/B runs).
- Fixed in the DeepStream ledger: on a congested link the parser hands over frames without a timestamp and the jitter buffer stamps the rest by arrival; those frames were not counted as received and their gaps were counted as lost (a camera throttled to 0.3 Mbit/s for 60 s: 1,167 counted lost where 541 were missing). Holes now wait 10 s for late frames. `--packet-log`, `scripts/ds_ledger_probe.sh` and `scripts/ledger_check.py` check the ledger against every buffer.
- Fixed in the DeepStream app: memory grew 330 MB an hour because the live fusion kept every identity's history and closed track.
- Soak: `scripts/ds_soak.sh` removes a leftover pipeline before sampling, takes `MEAN_GAP` and `DROP_ON_LATENCY`; a fault is charged with loss up to 25 s after it ends, to cover the ledger's late confirmation. Results of the 1-hour soaks in docs/findings.md section 8.6.
- Fixed in the DeepStream app: a wall-clock step read as latency (the host's time service stepped the clock 9.4 s under a soak, which recorded a p99 of 9,496 ms). Latency samples are left out for 5 s after a step, and steps are exported as `turnstile_clock_steps`.
- Fixed in the DeepStream ledger: a frame stamped early, with a number already seen, left the hole it belonged to open, and the hole was counted as lost (an untouched camera, every frame received, counted 13 lost in 10 minutes). It now fills that hole if it opens within 10 s. `CAMS=30 scripts/ds_ledger_probe.sh` traces the soak's 30 cameras.
- WILDTRACK: `scripts/wildtrack_eval.py` scores per-view detection and the tracker and cross-camera fusion on its 7 calibrated views against the floor ground truth, with YOLO11n and with the annotated boxes; `scripts/wildtrack_unzip.py` unpacks the archive, whose offsets wrap past 4 GiB.
- `scripts/soak_charts.py`: a soak's memory, p99, GPU temperature and faults against lost frames as charts on a UTC axis, and the numbers behind them (memory per 6 hours and per process, memory steps against throttles on every camera, each loss outside a fault window with the fault before it).
- The 72-hour soak, stopped at 20.3 hours by a Windows shutdown: no restart, 80 frames outside a fault window (all booked late after a fault on that camera), memory slowing from 78 to 12 MB/h with steps after throttles on every camera (docs/findings.md section 8.6).
- The 72-hour soak's rerun, stopped by choice at 32.7 hours: no restart, 12 frames outside a fault window (all booked late after a fault on that camera), memory still growing (10-27 MB/h after hour 18), all of it heap, with steps after throttles on every camera (docs/findings.md section 8.6).
- Fixed in the GPU path: PyAV's read timeout held the GIL on every socket read; NVDEC failed when torch created the CUDA context first.

## 0.3.0

- Engineering baseline: ruff, mypy, pytest markers and coverage, CI with unit and integration jobs, pre-commit, Makefile, ADRs.
- CLI split into `turnstile.cli` with a `turnstile` console entry point.
- `FrameSource` and `Detector` protocols for the three ingest designs and the detectors.
- Fixed: frames before the first keyframe were charged as lost on a camera's first connection; they are charged only after a reconnect.
- Fixed: the simulated building ignored its port arguments; the recorder config is now generated per instance.
- Queue wait: tracks lost inside the queue lane are stitched; Little's-law estimate added.
- IP cameras and recorders: ONVIF discovery and profiles, vendor RTSP paths, `probe-stream` (GOP, bitrate, VBR/CBR without decoding).
- Camera calibration page and headless mode.

## 0.2.0

- DeepStream pipeline with bitstream-driven scheduling, Docker Compose stack (MQTT, Prometheus, Grafana, DCGM).
- HOTA, IDF1 and MOTA on the floor plane; rendered multi-camera video with ground truth; `schedule-eval`.
- Soak against an external pipeline through its `/metrics`; audit bands from recounts; site export.

## 0.1.0

- Bench: camera emulator, simulated building, fault relay, frame ledger, threaded and multi-process ingest, dashboard, soak, budget.
- Synthetic building with ground truth; per-camera tracking, cross-camera fusion, door counting, queues.
