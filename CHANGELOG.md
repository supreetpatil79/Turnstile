# Changelog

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
