# Turnstile

A test bench for building-scale CCTV analytics: simulated RTSP cameras, a relay that breaks the network on a schedule, a pipeline that accounts for every frame, and a synthetic floor with ground truth for scoring footfall, queues and cross-camera identity.

![Dashboard during a soak](docs/dashboard.jpg)

## Results

- **Ingest:** 1080p CPU decode on an M4 tops out at ~31 cameras and then collapses; 640x360 substreams run 96 cameras at 99.7% on under three cores. [Details](docs/findings.md#2-ingest-ceiling-decode-the-substream-record-the-main-stream)
- **Faults:** 30 cameras, 45 random faults in 20 minutes: zero frames lost outside a fault window; recovery after a cut or a camera reboot costs ~6 s beyond the fault. [Details](docs/findings.md#3-faults-and-recovery)
- **Counting:** without cross-camera identity, overlapping cameras over-count footfall by 71%; fusion brings it to +8% over an hour with a rush (+3% in normal traffic). Queue wait under saturation is still weak. [Details](docs/findings.md#4-counting-people-once-across-cameras)
- **Budget:** 30 cameras at 2 Mbit/s is 648 GB/day; analysing on site sends ~13 MB/day upstream. [Details](docs/findings.md#5-network-and-bill)

## Quick start

Requires Python 3.11+, `ffmpeg` and `mediamtx` (`brew install ffmpeg mediamtx`).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m turnstile sweep --cams 8,16,32 --stream sub --detector null
```

## Usage

```bash
python -m turnstile building --cams 8                    # simulated building, main + substreams
python -m turnstile relay --schedule examples/faults.json  # fault-injecting relay on :9554
python -m turnstile run --cams 8 --port 9554 --duration 0 --dashboard 8088
python -m turnstile sweep --cams 16,32,48 --stream sub   # camera-count sweep
python -m turnstile soak --cams 30 --hours 72 --stream sub --sample-fps 5
python -m turnstile analytics --minutes 60               # footfall / queue / identity vs ground truth
python -m turnstile budget --cams 30 --main-mbps 2        # bandwidth, storage, cost
```

`python -m turnstile <command> --help` lists every option. Ingest designs: `--arch threads|procs|cuda`; decode: `--hwaccel videotoolbox|cuda`; detector: `--detector null|cost|yolo|trt`.

## Layout

| path | |
|---|---|
| `turnstile/sim/` | camera emulator, building (MediaMTX + cameras), fault relay |
| `turnstile/pipeline/` | readers, frame ledger, threaded and multi-process ingest, dashboard |
| `turnstile/gpu/` | NVDEC + TensorRT path, frames kept on the GPU |
| `turnstile/world/`, `turnstile/analytics/` | synthetic building with ground truth; tracking, cross-camera identity, counting |
| `turnstile/soak.py`, `turnstile/budget.py` | long runs under random faults; site budget |
| `scripts/` | decode and GPU benchmarks, GPU self-check, TensorRT export |

## Development

```bash
.venv/bin/python -m pytest -q
```

## Docs

- [Findings](docs/findings.md): measurements, what broke, what is still weak
- [Running on an NVIDIA GPU](docs/gpu-4070.md)
