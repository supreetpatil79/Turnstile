# Trial runbook: a building with eight live cameras

The plan for a 2-3 day trial on an existing pipeline that falls behind at eight streams while the GPU sits mostly idle. Measure first, fix the first bottleneck, re-measure, write it down.

## Hour 0-2: inventory and baseline

```bash
# every camera: codec, resolution, fps, GOP, bitrate, main vs substream
ffprobe -v error -rtsp_transport tcp -show_streams -select_streams v rtsp://<recorder>/<cam> | grep -E "codec_name|width|height|r_frame_rate|bit_rate"
turnstile grab --url rtsp://<recorder>/<cam> --out cam01.jpg      # a frame per camera, for calibration
```

Run their pipeline at 4 and at 8 streams, and record alongside it:

```bash
nvidia-smi dmon -s ucm -d 1 > gpu.log          # sm %, NVDEC %, NVENC %, memory, per second
pidstat -u -t -p <pipeline pid> 1 > cpu.log    # CPU per thread: one pinned thread is the classic sign
```

Put the fault relay between their pipeline and the recorder so link failures are under our control:

```bash
turnstile relay --upstream-host <recorder> --upstream-port 554 --listen 9554 --events relay.jsonl
```

## Hour 2-8: find the first bottleneck

"Falls behind while the GPU sits idle" means the GPU is waiting on something. In order of likelihood:

| Hypothesis | What it looks like | Confirm with |
|---|---|---|
| Decode on the CPU, not NVDEC | NVDEC column near 0; decoder threads busy | `nvidia-smi dmon`, `pidstat -t` |
| One inference call per frame per stream | GPU busy in short bursts, low average; batch size 1 | Nsight Systems timeline (`nsys profile -t cuda,nvtx,osrt`) |
| Frames copied GPU→CPU→GPU between stages | memcpy blocks between kernels in the timeline | `nsys` CUDA memcpy rows |
| Python per-frame work under one GIL | one thread at 100%, the rest idle | `py-spy dump --pid` / `py-spy top` |
| Tracker or ReID on the CPU, synchronous | inference finishes, then waits on CPU | stage timestamps, `py-spy` |
| Decoding main streams instead of substreams | high decode load for no accuracy gain | ffprobe resolution of what is actually pulled |
| Default decoder threading oversubscribing cores | load average far above cores, falling throughput | `pidstat -t`, thread counts |

Fix the first one confirmed, re-run 4 and 8 streams, and record the before/after numbers. Then the next.

## Day 1 evening: calibrate and scale

```bash
turnstile calibrate --image cam01.jpg --cam cam01 --url rtsp://<recorder>/<cam01-sub> --site site/site.yaml
```

Four or more floor points per camera, spread across the view; aim for RMS under 0.1 m. Then scale past the real eight cameras with emulated ones fed from recordings of theirs:

```bash
turnstile clip --src cam01_recording.mp4 --sub --out media/real_sub.mp4
turnstile sweep --cams 8,16,24,30 --stream sub --sub-clip media/real_sub.mp4 --detector null
```

## Day 2: overnight soak and the report

```bash
turnstile soak --cams 8 --hours 12 --stream sub --external-metrics http://<pipeline>:9108/metrics
```

The report:

1. What broke first, with the measurement that showed it.
2. Before/after streams sustained, GPU and NVDEC utilisation, p99 latency.
3. Frames lost overnight: by fault, and unexplained (the number that must be zero).
4. Accuracy on their footage (counts vs a hand count of a few 15-minute windows).
5. What I would do next, in order, with the expected effect of each.
