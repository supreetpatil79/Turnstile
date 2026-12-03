# Architecture

## Thesis: compute follows people, not cameras

A standard multi-camera pipeline spends the same decode and inference on every camera, all the time. Cost grows with the number of cameras, and most of that compute looks at empty corridors. In a building, what should grow with load is the number of people.

Recorders encode substreams as VBR H.264/H.265, so the size of each compressed frame already says how much changed: an empty scene compresses to almost nothing, a person walking through it does not. That signal is available before decoding, for free. FloorSense uses it to decide, per camera and per frame, what to decode and what to show the detector:

- **Idle** (bitstream quiet, nobody tracked): keyframes only, about one frame per GOP.
- **Active** (bitstream shows motion, or the tracker holds someone in view): full analytics rate, 5 fps.
- **Waking mid-GOP**: the current GOP's compressed packets are kept (a few KB when idle) and decoded in a burst, so detection starts on the frame where motion appeared, not at the next keyframe.
- **Never confident by default**: a camera without an empty-scene calibration (learned while the building is closed) is always active. A busy camera can never teach itself that busy is normal.

Measured on rendered video with ground truth: [findings, section 6](findings.md#6-compute-follows-people).

## Production pipeline (DeepStream)

```
recorder (NVR) ── RTSP substreams ─▶ nvurisrcbin ×N  (auto-reconnect)
                                       │  parser probe:  packet size → activity scheduler
                                       │  NVDEC probe:   drop frames the scheduler did not pick
                                       ▼
                          nvstreammux (batch N, 640x360)
                                       ▼
                          nvinfer (YOLO11, TensorRT FP16, people only)
                                       ▼
                          nvtracker (NvDCF)
                                       ▼
                          nvdsanalytics (door lines, queue ROI per camera)
                                       │  probe: bbox foot → floor metres (homography)
                                       ▼
            cross-camera fusion → door counts, occupancy, queue → 15-min reports → MQTT
                                       │
                          Prometheus /metrics ─▶ Grafana  ◀─ DCGM (GPU, NVDEC)
```

| Decision | Why |
|---|---|
| Detect on substreams, record main streams | 1080p CPU decode collapses past ~31 cameras; 360p substreams run 96 on three cores. People at 360p are still 40-200 px tall at these camera heights. |
| Gate frames after NVDEC, not before | NVDEC is separate silicon and cheap; the detector and tracker are the GPU cost. Dropping before the muxer means idle cameras never occupy a batch slot. |
| Scheduler logic in plain Python, outside the probes | The same code runs in the simulator experiment and in the DeepStream probes, and is unit-tested without a GPU. |
| Tracker presence keeps a camera awake | People standing still (queues, browsing) barely change the bitstream; without this, their tracks fragment. |
| Fusion by floor position in production | On footfall, position-only fusion matched ReID in simulation. NvDCF's ReID embeddings are the next step for unique-visitor and dwell metrics. |
| Same metric names as the bench | `turnstile soak --external-metrics` drives the DeepStream app through the fault relay and scores it exactly as it scores the bench pipeline. |
| Watchdog exits on a stalled pipeline | Restarting a container is a known-good state; a pipeline wedged half-alive is not. Docker restarts it; the soak report records the gap. |

## What leaves the building

Counts, occupancy, queue length and wait, per 15-minute window, plus alert metadata: ~13 MB/day for 30 cameras. Video, frames and appearance features stay on the box.

## Verifying it

| Question | Tool |
|---|---|
| Does it keep up? Where do frames go? | `turnstile sweep`, the frame ledger, Grafana |
| Does it survive the building's network? | `turnstile soak` (seeded faults, explained vs unexplained loss, recovery overhead, leak slopes) |
| Are the numbers right? | `turnstile analytics` (HOTA, IDF1, MOTA, footfall error vs ground truth) |
| What does the scheduler cost in accuracy? | `turnstile schedule-eval` (busy / quiet / night) |
| What does it cost to run? | `turnstile budget` |
