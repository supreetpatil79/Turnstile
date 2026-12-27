# Turnstile

People counting from a building's existing CCTV on one on-site GPU box: a DeepStream pipeline (decode on NVDEC, YOLO11n on TensorRT, tracking, placing people on the floor plan, merging them across cameras), and the test bench that checks it. The bench has emulated RTSP cameras, a relay that cuts, freezes and throttles links on a schedule, a ledger that accounts for every frame, and a synthetic building with ground truth.

![Dashboard during a soak](docs/dashboard.jpg)

## Results

Measured on an RTX 4070 (Ryzen 9 9950X3D, WSL2) unless marked. Each row links to the command and the log it came from.

| | result | |
|---|---|---|
| Naive pipeline, 4 streams | 64.4 of 100 frames/s; at 8 streams the GPU was busy 25.1% of the time (Nsight Systems) | [8.1](docs/findings.md#81-the-postings-problem-behind-at-eight-streams-gpu-mostly-idle) |
| Same bench after profiling (nsys, py-spy) and fixing one bottleneck at a time | 30 1080p streams: 749.5 of 750 frames/s, p99 33.8 ms | [8.1](docs/findings.md#81-the-postings-problem-behind-at-eight-streams-gpu-mostly-idle) |
| DeepStream, 30 camera substreams, every frame | 750 detector frames/s, p99 60.6 ms, 41.5% of the GPU, no frame lost | [8.3](docs/findings.md#83-deepstream-30-camera-substreams-on-one-rtx-4070) |
| 1-hour soak, 30 cameras, 19 injected faults | 0 frames lost outside a fault window, 0 restarts, p99 at most 96.9 ms | [8.6](docs/findings.md#86-soak-30-cameras-for-an-hour-under-injected-faults) |
| Longest soak, 30 cameras, planned 72 h | stopped by choice at 32.7 h: 0 restarts, 12 of 87.4 M frames lost outside a fault window; memory 1.9 → 2.9 GB and still growing | [8.6](docs/findings.md#the-72-hour-rerun-stopped-by-choice-at-327-hours) |
| WILDTRACK, 7 real overlapping cameras, one person counted once | MOTA 0.82 from the annotated boxes, 0.32 from YOLO11n at 640 px | [8.7](docs/findings.md#87-counting-people-once-across-real-cameras-wildtrack) |
| Network (computed by `turnstile budget`) | 30 cameras at 2 Mbit/s record 648 GB/day; analysing on site sends about 13 MB/day | [5](docs/findings.md#5-network-and-bill) |
| Compute follows people (simulated, rendered footage) | the detector runs on 66% of the standard pipeline's frames when quiet and 25% at night, at the same footfall | [6](docs/findings.md#6-compute-follows-people) |

## What broke first

- **The replay rig.** `ffmpeg -stream_loop` froze timestamps at the loop point, and the pipeline looked 22 s behind when it was keeping up. The frame ledger caught it ([1](docs/findings.md#1-the-first-thing-that-broke-was-the-replay-rig)).
- **The naive pipeline**, at four streams: batch-1 PyTorch inference whose kernel launches ran under one GIL, with the GPU waiting on Python ([8.1](docs/findings.md#81-the-postings-problem-behind-at-eight-streams-gpu-mostly-idle)).
- **The first hour under faults:** one camera reconnecting cost the other 29 frames, because nvurisrcbin's `drop-on-latency` is on by default; and memory grew 330 MB an hour because the live fusion kept every identity's history ([8.6](docs/findings.md#86-soak-30-cameras-for-an-hour-under-injected-faults)).

## Known limits

- The cameras are emulated: MOT17 footage served over RTSP. No physical IP camera or recorder has been tested.
- The detector is the weak part. YOLO11n at 640 px finds 52.4% of the people in each WILDTRACK view and 38.2% of the people labelled in MOT17.
- No soak has reached 72 hours (20.3 and 32.7 hours), and the DeepStream app's memory was still growing when the longer one stopped.
- Queue wait time is weak when the queue saturates. The synthetic building's detector and ReID are simulated.
- `turnstile budget` prices are placeholders, not quotes.

## Run it

Requires Python 3.10+, `ffmpeg` and `mediamtx`.

```bash
make install
turnstile sweep --cams 8,16,32 --stream sub --detector null   # camera-count sweep on the CPU
turnstile analytics --minutes 60                              # synthetic building against ground truth
```

On an NVIDIA box: [docs/deepstream.md](docs/deepstream.md) for the pipeline and its Compose stack, [docs/gpu-4070.md](docs/gpu-4070.md) for the bench. A soak of the DeepStream pipeline: `scripts/ds_soak.sh NAME HOURS 30 all 1`. `turnstile <command> --help` lists every command's options; `make check` runs ruff, mypy and the unit tests.

## Docs

- [Findings](docs/findings.md): every measurement, with its command, and what is still weak
- [Architecture](docs/architecture.md) and [decision records](docs/adr)
- [Running the DeepStream pipeline](docs/deepstream.md) · [Bench on an NVIDIA GPU](docs/gpu-4070.md)
- [Trial runbook](docs/trial-runbook.md) · [Cameras and recorders](docs/cameras-and-nvrs.md) · [Privacy](docs/privacy.md)
