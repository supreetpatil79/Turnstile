# Turnstile

People counting across a building's existing CCTV, built so that compute follows people instead of cameras: a DeepStream pipeline for one on-site GPU box, and the test bench that proves it (simulated cameras, a relay that breaks the network on a schedule, a ledger that accounts for every frame, and a synthetic building with ground truth).

![Dashboard during a soak](docs/dashboard.jpg)

## Results

- **Compute follows people:** the compressed bitstream says which cameras show movement before anything is decoded. Detector load drops to 65% of a standard pipeline in quiet hours and 26% at night, with the same footfall accuracy and HOTA within 0.01-0.03. [Details](docs/findings.md#6-compute-follows-people)
- **Ingest:** 1080p CPU decode on an M4 tops out at ~31 cameras and then collapses; 640x360 substreams run 96 cameras at 99.7% on under three cores. [Details](docs/findings.md#2-ingest-ceiling-decode-the-substream-record-the-main-stream)
- **Faults:** 30 cameras, 45 random faults in 20 minutes: zero frames lost outside a fault window; recovery after a cut or a camera reboot costs ~6 s beyond the fault. [Details](docs/findings.md#3-faults-and-recovery)
- **Counting once across cameras:** without cross-camera identity, overlapping cameras over-count footfall by 71%; fusion brings it to +8% over an hour with a rush. Queue wait under saturation is still weak. [Details](docs/findings.md#4-counting-people-once-across-cameras)
- **Budget:** 30 cameras at 2 Mbit/s is 648 GB/day; analysing on site sends ~13 MB/day upstream. [Details](docs/findings.md#5-network-and-bill)
- **On an RTX 4070:** DeepStream with NVDEC, YOLO11n as a TensorRT FP16 engine and NvDCF runs 30 camera substreams, every frame, at a p99 of 60.6 ms on 41.5% of the GPU, with nothing lost. An hour under 19 injected faults: no frame lost outside a fault, no restart, no growth in threads or file handles; whether memory levels off is for the 72-hour run. [Details](docs/findings.md#8-results-on-an-rtx-4070)
- **Counting once on real cameras:** on WILDTRACK's 7 calibrated views, fusion counts the people on the floor to within 1.4 of 23.8 per frame from the annotated boxes; from YOLO11n at 640 px, which finds half the people in each view, the detector is the gap. [Details](docs/findings.md#87-counting-people-once-across-real-cameras-wildtrack)

## Quick start

Requires Python 3.10+, `ffmpeg` and `mediamtx` (`brew install ffmpeg mediamtx`).

```bash
make install
turnstile sweep --cams 8,16,32 --stream sub --detector null
```

On an NVIDIA box: [docs/deepstream.md](docs/deepstream.md).

## Usage

```bash
turnstile building --cams 8                    # simulated building, main + substreams
turnstile relay --schedule examples/faults.json  # fault-injecting relay on :9554
turnstile run --cams 8 --port 9554 --duration 0 --dashboard 8088
turnstile sweep --cams 16,32,48 --stream sub   # camera-count sweep
turnstile soak --cams 30 --hours 72 --stream sub --sample-fps 5
turnstile soak --cams 9 --hours 72 --external-metrics http://localhost:9108/metrics   # soak the DeepStream app
turnstile analytics --minutes 60               # footfall / queue / HOTA, IDF1, MOTA vs ground truth
turnstile schedule-eval --name quiet --arrivals 3   # scheduling policies vs accuracy, rendered video
turnstile site-export --out site/site.yaml     # site file for the DeepStream app
turnstile discover                              # ONVIF cameras on the network
turnstile probe-stream --url rtsp://nvr/cam01_sub   # GOP, bitrate, VBR or CBR, without decoding
turnstile grab --url rtsp://nvr/cam01_sub --out cam01.jpg
turnstile calibrate --image cam01.jpg --cam cam01 --site site/site.yaml   # click floor points -> homography
turnstile audit --live live.jsonl --recount recount.jsonl
turnstile budget --cams 30 --main-mbps 2        # bandwidth, storage, cost
```

`turnstile <command> --help` lists every option.

## Layout

| path | |
|---|---|
| `deepstream/` | production pipeline: nvurisrcbin → nvinfer (YOLO, TensorRT) → nvtracker → nvdsanalytics, scheduler probes, reports, metrics |
| `deploy/` | Docker Compose: pipeline, MQTT, Prometheus, Grafana, DCGM exporter |
| `turnstile/sched/` | bitstream activity detector and per-camera scheduler (shared by the bench and DeepStream) |
| `turnstile/sim/` | camera emulator, building (MediaMTX + cameras), fault relay |
| `turnstile/pipeline/` | bench pipeline: readers, frame ledger, threaded and multi-process ingest, dashboard |
| `turnstile/world/`, `turnstile/analytics/` | synthetic building, renderer, tracking, cross-camera fusion, counting, HOTA / IDF1 / MOTA |
| `turnstile/nvr.py` | ONVIF discovery and profiles, vendor RTSP paths, stream probe |
| `turnstile/soak.py`, `audit.py`, `budget.py`, `site.py`, `calibrate.py` | long runs under faults, recount error bands, site budget, site files, camera calibration |
| `turnstile/gpu/`, `scripts/` | NVDEC + TensorRT bench path, GPU self-check, benchmarks |

## Development

```bash
make check              # ruff, mypy, unit tests
make test-integration   # real recorder and camera processes
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Design decisions are recorded in [docs/adr](docs/adr).

## Docs

- [Architecture](docs/architecture.md): the design and why
- [Decision records](docs/adr): substreams, the frame ledger, bitstream scheduling, cross-camera identity, DeepStream
- [Findings](docs/findings.md): measurements, what broke, what is still weak
- [Running the DeepStream pipeline](docs/deepstream.md)
- [Bench on an NVIDIA GPU](docs/gpu-4070.md)
- [Trial runbook](docs/trial-runbook.md): eight live cameras, a pipeline that falls behind, three days
- [Cameras and recorders](docs/cameras-and-nvrs.md): stream settings, NVR limits, network, time, night
- [Privacy](docs/privacy.md): what is kept, for how long, and what leaves the building
