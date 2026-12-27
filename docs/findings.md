# Findings

All numbers are from an Apple M4 (10 cores, 16 GB) unless stated. Ingest sweeps use `--detector null` so they measure getting frames in, not inference; each point is 20 s after a 5 s warm-up. Raw output goes to `results/` (not committed); `scripts/bench_decode.sh` reproduces the ingest tables.

## 1. The first thing that broke was the replay rig

`ffmpeg -re -stream_loop -1 -ss <offset> -c copy` froze timestamps at the loop point (hundreds of packets with one PTS) and ran cameras at 26-28 fps instead of 25. The pipeline reported up to 22 s of lag on cameras that were keeping up. `sim/camera.py` replaces it: packets loaded once, timestamps rewritten to be continuous, frame *n* sent at `t0 + n/fps`. Lag at 16 cameras went from 22 s to 5 ms. The ledger is what caught it; without frame-level accounting this would have been reported as a pipeline bottleneck.

## 2. Ingest ceiling: decode the substream, record the main stream

Share of frames processed (CPU % of one core) for 1080p25 main streams at 3 Mbit/s:

| ingest design | 24 cams | 32 cams | 40 cams | 48 cams |
|---|---:|---:|---:|---:|
| threads, ffmpeg default decode threads | 100% (498) | 65.0% (644) | 10.2% | 20.3% |
| threads, 2 decode threads per stream | 100% (493) | **99.6%** (698) | 35.8% | 13.9% |
| 6 decoder processes, shared memory | 100% (535) | 87.5% (694) | 20.9% | 9.5% |
| threads, VideoToolbox hardware decode | 100% (**249**) | 57.3% (526) | 31.2% | 12.7% |

And for 640x360 substreams at 512 kbit/s:

| ingest design | 32 cams | 64 cams | 96 cams |
|---|---:|---:|---:|
| threads, 1 decode thread per stream | 100% (93) | 100% (163) | 99.1% (309), p99 141 ms |
| 6 decoder processes | 99.8% (103) | 99.8% (179) | **99.7% (269), p99 76 ms** |

What this says:

- **1080p decode on this CPU tops out at ~750-790 frames/s, about 31 cameras.** Past that the pipeline doesn't plateau, it collapses: frames age past `--max-age` while queued and get shed, and with default threading 48 cameras decode *fewer* frames than 32.
- **ffmpeg's default of one decode thread per core per stream oversubscribes the machine.** Two threads per stream took 32 cameras from 65% to 99.6%.
- **Processes didn't help, so the limit is decode work, not the GIL.** Measured rather than assumed; the stage timings agree (below).
- **Hardware decode halves CPU but caps lower**: VideoToolbox saturates before the CPU path does, and colour conversion still runs on the CPU.
- **Substreams change the problem.** 96 cameras at 99.7% on under three cores. FloorSense needs ~5 fps per camera for footfall; decode the 360p substream for detection and keep the 1080p main stream on the recorder for evidence.
- **Reading the stage timings:** at 24 cameras a reader spends ~38 ms per frame waiting on the network (idle, ahead of the camera); at 32 that wait drops to 1.3 ms and decode climbs to 37 ms per frame. Wait time near zero means the reader is behind the camera.

## 3. Faults and recovery

`turnstile soak --cams 30 --hours 0.34 --mean-gap 30 --stream sub --sample-fps 5 --detector cost --batch 8`: 30 cameras through the fault relay, sampled at 5 fps for detection, with a detector that models one GPU (one batch at a time, 8 ms + 1.5 ms per image). A seeded schedule fired 45 faults in 20 minutes: link cuts, freezes, throttling, added latency and camera power-cycles (the camera process is killed and restarted).

| | |
|---|---|
| frames received | 892,151 |
| frames meant for detection that were processed | 85.6% (the rest were inside fault windows) |
| **loss outside any fault window** | **0 frames** |
| recovery after a link cut, beyond the cut itself | median 5.7 s, max 7.4 s (6 isolated cuts) |
| recovery after a camera reboot, beyond the reboot | median 6.1 s, max 7.1 s (4 isolated reboots) |
| worst p99 capture-to-processed latency | 571 ms |
| threads / file handles | 337 → 336 / 101 → 101 |
| memory | 192 → 196 MB over the last 10 minutes; too short a run to call a leak either way |

Recovery overhead is three things in series: retry backoff (four 0.25 s retries, then exponential to 4 s with jitter), the RTSP handshake, and waiting for the next keyframe (the substream GOP is 2 s). Frames that arrive before that keyframe are counted as lost, not silently dropped. Shorter substream GOPs and a lower backoff cap are the two levers; both cost something (bitrate, reconnect storms) and the soak measures the trade.

Two accounting bugs found while reading this report: frames before the first keyframe after a reconnect were not counted anywhere (now `lost_upstream`), and back-to-back faults on one camera made the earlier fault's loss look like the later one's recovery overhead (now excluded from that metric).

The 72-hour run belongs on the GPU box: `docs/gpu-4070.md`.

## 4. Counting people once across cameras

`turnstile analytics`: a 40 x 24 m atrium, 3 doors, a café, a shop and a service counter; 9 cameras at 3.5 m covering 87% of the floor (56% by two or more cameras); visitors arrive at 15/min with a 10-minute rush at 2.2x, browse, queue, leave. A simulated detector adds occlusion, distance-dependent misses, box jitter, false positives and noisy appearance embeddings. One crowd, one set of detections, three estimators. 60 minutes, 1,092 visitors, 1.5 M detections:

| estimator | footfall error | occupancy error | queue length error | identities per visitor | identity purity |
|---|---:|---:|---:|---:|---:|
| each camera counts on its own | **+70.7%** | 26.9% | 0.77 | 12.1 | - |
| fusion by floor position | **+8.3%** | 13.0% | 1.53 | 1.30 | 0.73 |
| fusion by position + ReID | +11.6% | 10.3% | 1.19 | 1.38 | 0.77 |

The same hour in standard tracking metrics (floor plane, 1 m match radius as in WILDTRACK, scored wherever some camera can see; HOTA per TrackEval, the rest via py-motmetrics):

| estimator | HOTA | DetA | AssA | IDF1 | MOTA | ID switches |
|---|---:|---:|---:|---:|---:|---:|
| each camera on its own | 0.376 | 0.597 | 0.237 | 0.377 | 0.466 | 65,527 |
| fusion by floor position | 0.395 | 0.661 | 0.237 | 0.452 | 0.738 | 14,281 |
| fusion by position + ReID | **0.464** | **0.702** | **0.307** | **0.526** | **0.775** | 15,887 |

On identity, ReID wins clearly; association (AssA) is where the remaining gap is, mostly during the rush.

With a weaker ReID model (embedding noise doubled, `--reid-noise 0.35`), the ReID estimator's footfall error rises to +19.0% and identities per visitor to 1.67: weak appearance cannot re-link people across blind spots, so they are split, and each split near a door can count again. ReID quality is a footfall-accuracy input that can be measured here before picking a model.

Without cross-camera identity, a building with overlapping cameras reports 70% more visitors than it had. Scoring against truth found four bugs that a demo video would not have shown:

1. **Queue camera looking down the line**: people hid behind each other and queue length was off by 5 people. Mounted side-on, error fell to 0.6.
2. **Door line jitter**: a 0.4 m hysteresis band let position noise from distant cameras count one person twice; 1.0 m fixed it.
3. **Simultaneous births**: two cameras picking someone up in the same tick each minted an identity. New tracks are now clustered across cameras before identities are created.
4. **One-to-one assignment across cameras**: Hungarian matching made new tracks from different cameras compete for the same identity; the loser became a duplicate (north door 62 counted vs 51 true). Assignment is now one-to-one within a camera and many-to-one across cameras (55 vs 51). Footfall error over 10 minutes of normal traffic went from +22% to +3%.

What is still weak, and said plainly:

- **Footfall error grows with crowding**: +6% in the first 15-minute window, +18% during the rush. Identity swaps at doorways under density.
- **Queue wait time is still weak when the queue saturates.** True waits reach ~6 minutes, and identities fragment in a long, still line (48-63 measured visits per window against 29-37 real ones). Stitching tracks lost inside the lane and estimating wait by Little's law cut the mean error from ~157 s to ~118 s: better, not solved. Queue *length* stays within ~1.2 people; what remains wrong is the departure rate, still inflated by fragments. Next: count service completions at the counter line instead of zone exits.
- **ReID did not improve footfall here** (+11.6% vs +8.3%): door counting depends on short-range continuity, which position already gives. ReID earns its place on unique visitors and dwell across the building (purer identities, better occupancy), not on door counts.
- The detector and the ReID embeddings are simulated. Their failure modes are modelled, not measured; the next step is real detections on real multi-camera footage.

## 5. Network and bill

`turnstile budget --cams 30 --main-mbps 2` reproduces the posting's figure: 60 Mbit/s, **648 GB/day**, 19.4 TB for 30 days of retention. Shipping main streams to the cloud would use 60-120% of a 100 Mbit/s uplink: not an option. Shipping substreams (15 Mbit/s) is possible but puts analytics at the mercy of the link. Analysing on site and sending only the 15-minute reports and alert clips uses ~13 MB/day.

> **Live:** decode substreams, detect, track, place on the floor plan, merge across cameras, alerts.
> **Waits:** ReID re-linking across blind spots, a nightly recount of recorded footage to audit the live numbers, sampling frames for model improvement.
> **Never leaves the building:** video, frames, appearance embeddings. Counts, queues and alert metadata go up.

![Dashboard during a soak: fault windows shaded, per-camera loss](dashboard.jpg)

## 6. Compute follows people

`scripts/bench_schedule.sh`: the atrium rendered through all 9 cameras as VBR H.264 substreams (640x360, CRF, 2 s GOP: how recorders encode them), with people drawn at the right size and depth order and ground truth kept per frame. Each policy sees only the compressed packet sizes when deciding what to decode and what to show the detector; tracking and fusion then run on the frames it chose. Three traffic levels, 6 minutes each after a 4-minute warm-up. This table is the run on the RTX 4070 machine (`results/schedule-bench.log`, `results/schedule-<traffic>/result.json`). The detector here is a sensor model fed from ground truth, not YOLO, which finds none of the rendered people (section 8.4).

| traffic | policy | frames decoded | frames to detector | HOTA | IDF1 | MOTA | footfall (true) |
|---|---|---:|---:|---:|---:|---:|---:|
| busy, 15/min | standard (every 5th frame) | 100% | 20% | 0.517 | 0.672 | 0.816 | 94 (86): +9.3% |
| | **activity + tracks** | 94% | 18.7% | 0.556 | 0.672 | 0.817 | 89 (86): +3.5% |
| quiet, 3/min | standard | 100% | 20% | 0.766 | 0.909 | 0.951 | 13 (13) |
| | activity only | 51% | 10.8% | 0.702 | 0.848 | 0.878 | 13 (13) |
| | **activity + tracks** | **64%** | **13.2%** | **0.794** | **0.933** | 0.950 | 13 (13) |
| night, 0.5/min | standard | 100% | 20% | 0.837 | 0.991 | 0.982 | 2 (2) |
| | activity only | 12% | 3.8% | 0.697 | 0.896 | 0.812 | 2 (2) |
| | **activity + tracks** | **19%** | **5.1%** | 0.836 | 0.988 | 0.977 | 2 (2) |
| any | keyframes only | 2% | 2% | 0.04-0.07 | 0.08-0.13 | 0.05-0.07 | -99 to -100% |

The bitstream activity signal, against "someone is in view": 97.7-100% of occupied frames caught at 90.9-92.9% precision; median wake-up latency 0 s, p90 at most 1.58 s. An earlier run of the same command on a Mac gave the same picture with small differences (busy footfall +4.7% standard against +1.2% activity + tracks); in 6 busy minutes a few people either way moves the error by several percent.

What this says:

- **Detector load follows occupancy, not camera count**: about the same as the standard pipeline when the building is busy (18.7% of frames against 20%), 66% of it when quiet, 25% at night, at the same or better footfall accuracy and within 0.01 HOTA (better when busy and quiet). For a box sized for peak hours, the off-peak headroom is where nightly recounts and model work can run.
- **Motion alone is not enough.** People standing still (queues, browsing) barely change the bitstream, so motion-only scheduling lets their camera sleep and their tracks fragment (night HOTA 0.697). Letting the tracker keep a camera awake while it holds someone fixed it (0.836).
- **Sleeping cameras make fewer mistakes.** In the quiet scenario, tracking was better than the standard pipeline (IDF1 0.933 vs 0.909), most likely because a camera that is not running the detector on an empty floor cannot produce false positives there.
- **Calibrate when empty, fail open otherwise.** The first version learned each camera's idle level online and caught 18% of occupied frames: in a busy building, cameras never see an empty scene, and busy became the baseline. Each camera now learns its empty-scene frame size while the building is closed; without that calibration it stays fully active.
- **Keyframes alone are useless for counting** (0.5 fps loses nearly everyone), which is why waking mid-GOP decodes the held-back packets instead of waiting for the next keyframe.

Caveats: the rendered people are flat shapes on a textured floor and the noise model is simple, so absolute frame sizes differ from a real camera; the activity detector only relies on the ratio to the camera's own empty level. The next check is the same experiment on real recordings re-encoded as VBR (WILDTRACK), and in DeepStream on the GPU, where the saving shows up as detector batch occupancy and GPU utilisation.

## 7. Audited numbers

`turnstile audit --live reports.jsonl --recount recount.jsonl`: the DeepStream app re-runs the day's recordings overnight with `--policy all`, and each live 15-minute report is published with the p90 relative difference between live and recount over recent days, plus its bias. This measures what live shortcuts cost (scheduling, a camera stalled live but recorded fine); the detector's own error is measured against ground truth. Built and unit-tested; it needs real recordings to produce bands.

## 8. Results on an RTX 4070

Ryzen 9 9950X3D (28 threads visible to WSL), RTX 4070 12 GB, Windows 11 with WSL2 Ubuntu 24.04 (kernel 6.18.58), driver 621.40. Python stack: torch 2.15.0 (CUDA 13.2), torchvision 0.29.2, TensorRT 11.5.0.63, ultralytics 8.4.226, PyAV 19.0.2. Profilers: Nsight Systems 2026.5.2, py-spy 0.4.4, sysstat `pidstat`. The GPU also drives the Windows desktop, so every GPU % from `nvidia-smi dmon` below is an upper bound on the pipeline's own share: with nothing running it read 0.0% SM just after the runs in 8.1 and 8.2 (`results/gpu-idle-before.json`, `-after.json`), and 10.4% one morning (`results/slowclock/gpu-idle-before.json`). The Nsight "GPU busy" figures count only this process's kernels and copies.

**Check the VM clock first.** Under WSL2 the guest clock can run slow against the host (here at 0.9167 of real time, from a kernel tick that two time-sync services had driven off its default; [gpu-4070.md](gpu-4070.md) has the cause and fix). A slow clock makes every rate and latency measured inside the VM wrong by that factor, and the camera simulators fall behind real time. Every number in this section was measured after the fix, with `python3 scripts/clock_check.py 20` before and after each batch of runs reading a VM/host ratio of 0.9997 to 1.0015 (`results/ladder/clock-*.txt`, `results/bench-4070.log`). An earlier set of 8.1 numbers, taken on the slow clock, is kept in `results/A/` and `results/slowclock/` and is not used here.

Footage is real: six MOT17 static-camera sequences (01, 02, 03, 04, 08, 09; CC BY-NC-SA 3.0, kept in `media/`, not committed), re-encoded as 1080p25 H.264 at ~2.7 Mbit/s main streams and 640x360 substreams, each served as its own RTSP camera; camera *i* plays sequence *i* mod 6 (`sim/building.py`). Rendered footage is used only for the scheduler and counting logic.

### 8.1 The posting's problem: behind at eight streams, GPU mostly idle

The trial runbook ([trial-runbook.md](trial-runbook.md)) says to measure the existing pipeline at 4 and 8 streams, profile it, fix the first bottleneck the profile names, re-measure, and repeat. Here the "existing pipeline" is `--arch naive` (`turnstile/pipeline/naive.py`), written the way such pipelines usually start: each camera thread decodes on the CPU, converts to BGR, and calls Ultralytics YOLO11n (PyTorch, 640 px) on that one frame. Each frame is uploaded to the GPU on its own and its results are copied back, and every frame's Python runs under one GIL.

Every stage was run by `scripts/ladder.sh`, which checks out each stage's own commit in a throw-away git worktree and runs `scripts/bench_stage.sh NAME CAMS [args]` on it. That wraps `turnstile sweep --cams CAMS [args] --clip <6 MOT17 main clips> --sub-clip <their substreams> --duration 45 --warmup 15` with `nvidia-smi dmon -s ucm -d 1` alongside. Each profile was taken with `scripts/profile_stage.sh NAME CAMS [args]`: `nsys profile -t cuda,nvtx,osrt --delay 25 --duration 20` on one run, then on a second run `pidstat -u -t`, `py-spy record` of all threads and of only the GIL holder (`--gil`), and three `py-spy dump`s. Outputs are in `results/ladder/<stage>/` and `results/ladder/profiles/` (`PROFILE=1 scripts/ladder.sh STAGE`); `scripts/analyze_profile.py` reduces each profile to `<name>-summary.txt`.

**Before: the naive pipeline** (`--arch naive --detector yolo --weights yolo11n.pt --size 1920x1080`):

| streams | frames/s offered | processed | max lag | p99 latency | GPU % (dmon) | CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 100 | 64.4 fps | 13.5 s | 14.4 s | 38.2 | 2.27 cores |
| 8 | 200 | 41.9 fps | 18.9 s | 25.5 s | 34.4 | 2.24 cores |

It falls behind at four streams, and adding four more makes it process *fewer* frames. The camera clock runs on while the readers block, so the RTSP buffers fill and frames are lost upstream (1,040 at 4 streams, 584 at 8, counted by the ledger). The GPU reads 34-38% in `nvidia-smi` while the pipeline is four to five times behind.

What the 8-stream profile says (`results/ladder/profiles/a0-naive-8cams-summary.txt`):

- **Nsight Systems:** the GPU is busy 25.1% of the 20 s window, running 16,593 kernels/s at a mean of 14.8 µs each. `cudaLaunchKernel` is 81.0% of CUDA API time. Host-to-device copies are only 28 MB/s, so the copies are not the problem.
- **py-spy:** 87.6% of all samples are inside `YoloDetector.__call__` → `Model.predict`. The thread holding the GIL is inside the detector in 88.8% of samples and inside PyTorch's module calls in 68.8%; its top leaf frames are `Conv2d._conv_forward` (16.9%) and `silu` (10.4%). Reading and decoding (`CameraReader._consume`) is 4.9%.
- **pidstat:** eight camera threads at 25.6-28.9% CPU each, 226% in total. None is pinned, but together they add up to one GIL.

So the bottleneck is batch-1 PyTorch inference whose CPU launch overhead runs under one GIL. The GPU sits idle between hundreds of tiny kernels, waiting for Python to launch the next one. CPU decode is not the problem yet. The 200 ms of timeline below shows it: sparse kernel slivers on the GPU row, and four of the eight camera threads launching CUDA calls in turn.

![Nsight Systems, naive pipeline at 8 streams: 200 ms](img/nsys-naive-8cams.png)

(This timeline and the one below are from the first capture of the same code, taken before the clock fix; `results/profiles/`. The re-profiles in `results/ladder/profiles/` show the same structure, with the figures quoted in the text.)

**The fixes, one at a time.** Each row is one change, re-measured at 4, 8, 16 and 30 streams. "Sustained" means the largest of those counts with ≥ 99.9% of frames processed and nothing lost upstream. The 30-stream columns show where the next limit appeared.

| stage | change (commit) | sustained | 8 streams: p99 / GPU % | 16 streams: processed | 30 streams: processed of 750 fps, p99, GPU %, NVDEC %, CPU | next bottleneck, from the profile |
|---|---|---:|---|---:|---|---|
| a0 | naive baseline (9819a3f) | none | 25.5 s / 34.4 | – | – | batch-1 PyTorch launches under the GIL |
| a1 | one batching worker: `--arch threads --batch 16 --workers 1`; detector warmed before the cameras start (6c1a477), after a first run caught the worker still importing torchvision under GIL starvation | 8 | 255.2 ms / 25.7 | 0.1% | 0 fps | at 16: camera threads hold the GIL in 83.5% of samples, in PyAV's demux call; GPU busy 3.7% (`a1-batch-16cams`) |
| a2 | stop PyAV's read timeout from taking the GIL on every socket read (522f6a1) | 16 | 30.0 ms / 39.4 | 100% | 352.3 fps, 262 ms, 32.3, –, 5.2 cores | the one worker thread pinned at 87% CPU on CPU decode, colour conversion, letterbox and NMS (`a2-gil-30cams`) |
| a3 | NVDEC decode: `--hwaccel cuda` | 16 | 32.5 ms / 38.5 | 100% | 316.8 fps, 376 ms, 42.1, 73.6, 6.4 cores | decoded frames downloaded to the host at 2.1 GB/s for CPU colour conversion; the worker still at 68% CPU (`a3-nvdec-30cams`) |
| a4 | frames stay on the GPU: `--arch cuda` (NVDEC planes to torch via DLPack, resize on the GPU, PyTorch YOLO11n); CUDA context flags fixed so FFmpeg and torch share it (a2b91cf) | 8 | 66.4 ms / 38.2 | 1.4% | 0 fps | per-frame NV12→RGB in 30 camera threads under the GIL: `nv12_to_rgb` 43.6% of GIL samples, a host→device copy and sync per frame; GPU busy 8.6% (`a4-gpu-resident-30cams`) |
| a5 | TensorRT engine (batch 1-32, 384x640, FP16) through Ultralytics: `--weights yolo11n.engine` | 8 | 31.1 ms / 39.0 | 1.7% | 0 fps | unchanged: inference was not the limit |
| a6 | copy the colour matrix to the GPU once (330a513) | 8 | 30.6 ms / 39.0 | 4.0% | 0 fps | `nv12_to_rgb` still 41.5% of GIL samples, launched once per frame (`a6-matrix-cached-30cams`) |
| a7 | convert per batch in the worker, on the detector's own CUDA stream (ba4274e) | 16 | 25.0 ms / 39.0 | 100% | 594.0 fps, 146 ms, 38.8, 73.8, 1.7 cores | worker at 59% CPU; Ultralytics post-processing (NMS, box scaling) 21.6% of GIL samples, with 199 MB/s of predictions copied to the host (`a7-batched-convert-30cams`) |
| a8 | call the TensorRT engine directly and run one batched NMS on the GPU (ee8e06e) | **30** | 22.7 ms / 37.8 | 100% | **749.5 fps (100%), 33.8 ms, 34.4, 73.6, 1.5 cores** | worker at 48% CPU; GPU busy 31.0% (`a8-direct-trt-30cams`) |

The full numbers per stage are in `results/ladder/<stage>/sweep.csv`, with the command in `command.txt` and the commit in `commit.txt`. The commands, from the repo root:

```bash
scripts/ladder.sh                        # every stage, each at its own commit: results/ladder/<stage>/
PROFILE=1 scripts/ladder.sh a8-direct-trt  # one stage's profile: results/ladder/profiles/
```

The stage list in `scripts/ladder.sh` holds each stage's commit, stream counts and arguments; a1 and a2 run the same arguments on the code before and after 522f6a1, a4 and a5 differ only in `--weights yolo11n.pt` against `yolo11n.engine`. The engine is built by `scripts/export_trt.py --weights yolo11n.pt --batch 32 --imgsz 384 640` (FP16, dynamic batch 1-32).

**After: 30 1080p streams, every frame**:

| streams | processed | p99 latency | GPU % (dmon) | NVDEC % | CPU |
|---:|---:|---:|---:|---:|---:|
| 8 | 200.0 of 200 fps | 22.7 ms | 37.8 | 22.2 | 0.58 cores |
| 16 | 400.0 of 400 fps | 20.8 ms | 31.8 | 42.5 | 0.80 cores |
| 30 | 749.5 of 750 fps | 33.8 ms | 34.4 | 73.6 | 1.47 cores |

Compared with the naive pipeline at 8 streams: p99 latency went from 25.5 s to 22.7 ms, and CPU from 2.24 cores to 0.58. At 30 streams the 200 ms timeline shows one TensorRT execution per batch of 16, dense kernel blocks, and camera threads asleep in `poll` between frames:

![Nsight Systems, optimised pipeline at 30 streams: 200 ms](img/nsys-optimised-30cams.png)

What this says:

- **Two layers of bottleneck, and the profile found both.** The posting's symptom (behind at eight streams, GPU idle) was per-frame inference launch overhead. Batching fixed eight streams, and the next wall was the GIL, not the GPU. Every step from there on was about getting Python out of the per-frame path. `nvidia-smi` never read above 48.5% at any stage, because the GPU was never the limit.
- **Moving frames to the GPU first made things worse** (a3→a4: 16 streams fell from 100% to 1.4%). The per-frame conversion moved from FFmpeg's C code into 30 Python threads launching small kernels under one GIL. It paid off only once conversion was batched (a7). The order of fixes matters, and only re-measuring after each one shows it.
- **Two of the fixes were bugs in this codebase, found by the profiler.** PyAV's `timeout=` callback takes the GIL on every FFmpeg I/O callback: with it on (a1), 16 streams processed 0.1%; with it off (a2, the same arguments), 100% at p99 64.0 ms. The replacement, FFmpeg's own RTSP socket timeout, raises only on its second expiry (10.2 s at a 5 s setting, measured), so it is set to half the read timeout and a test covers a frozen link. Also, NVDEC fails with `ENOTSUP` if torch creates the CUDA context first: FFmpeg needs the primary context with blocking sync, so the flags are set before the detector warms up, also with a test.
- **The direct TensorRT path gives the same boxes as Ultralytics.** `scripts/compare_trt_paths.py` on real frames matched 2781/2781 boxes (MOT17-04), 1483/1483 (MOT17-09) and 1357/1357 (MOT17-02) at IoU > 0.9, the worst IoU 0.976. It uses Ultralytics' predict NMS threshold (0.5); the first version used 0.7 and found extra boxes.
- **What limits it now:** at 30 main streams NVDEC is at 73.6%, the GPU is 31.0% busy, and the worker thread uses 48% of a core. The thread holding the GIL is in the camera threads' per-frame NVDEC hand-off (`CudaReader._convert`, 31.5% of samples) and their reads (29.4%). More than 30 streams was not measured in this ladder. Detecting on 640x360 substreams instead of 1080p main streams (section 2) is the next lever, and was not part of this ladder.

Caveats: a0, a3, a7 and a8 were re-profiled after the clock fix (`PROFILE=1 scripts/ladder.sh`, `results/ladder/profiles/`). The a1, a2, a4 and a6 profiles quoted in the table are from the first pass, on the slow clock (`results/profiles/`). Their shares of samples and of CPU are ratios, so a uniformly slow clock does not change them, but they were not repeated. a5 has no profile (its run was cut short when its tmux session was restarted); a6 profiles the same structure. "GPU busy" is the union of kernel and copy time over the span from the first to the last GPU activity in the 20 s capture (`scripts/analyze_profile.py`). In a1's 16-stream capture that span was only 4.5 s, because the run had collapsed and the GPU went quiet; its py-spy and pidstat data cover the full 15 s. `a1-batch16-16cams` and `a1-batch8` are the earlier profiles, taken before the warm-up fix.

### 8.2 Decode and TensorRT on the 4070

`scripts/bench_4070.sh` (log: `results/bench-4070.log`) on the same six MOT17 clips: `bench_decode.sh` (decode only, no detector, 20 s per count after 5 s warm-up), `bench_gpu.sh` (30 s after 10 s) and `check_gpu.py` (TensorRT timings). "Sustained" again means ≥ 99.9% of frames processed and nothing lost upstream.

**TensorRT, YOLO11n FP16 at 384x640** (`yolo11n.engine`, dynamic batch 1-32; 200 calls per batch size, `results/check-gpu.log`):

| batch | mean per batch | p99 per batch | images/s |
|---:|---:|---:|---:|
| 1 | 1.87 ms | 2.06 ms | 536 |
| 8 | 2.45 ms | 2.74 ms | 3,268 |
| 16 | 3.91 ms | 4.02 ms | 4,091 |
| 32 | 7.45 ms | 7.55 ms | 4,293 |

Batch 16 gives 95% of batch 32's throughput at half the wait. 30 cameras at 25 fps need 750 images/s, under a fifth of what batch 16 delivers.

**Decode: CPU against NVDEC** (`results/decode-*/sweep.csv`, `results/gpu-nvdec-*/sweep.csv`):

| design | 1080p main streams | 640x360 substreams |
|---|---|---|
| CPU, one process, threads (`--arch threads`) | 64 sustained, 10.1 cores, p99 877 ms | 64 sustained, 2.7 cores; 96: 32.9% |
| CPU, 6 decoder processes (`--arch procs --procs 6`) | 64 sustained, 11.4 cores, p99 42 ms | 128 sustained, 4.7 cores, p99 4.2 ms |
| NVDEC through PyAV, frames copied to the host (`--hwaccel cuda`) | 16 sustained (1.7 cores, NVDEC 43.9%); 32: 99.6% at NVDEC 86.8%; 48: 78.5% | – |
| NVDEC, frames left on the GPU (`--arch cuda --detector null`) | 32 sustained, 1.2 cores, NVDEC 74.1%; 48: 53.2% at NVDEC 99.3% | 48 sustained, 1.8 cores, NVDEC 37.8%; 64: 55.7% at NVDEC 40.0% |

NVDEC runs out between 32 and 48 1080p streams (99.3% busy at 48). Per stream it costs about a fifth of the CPU of software decode: 0.04 cores (1.2 cores for 32 main streams) against 0.18 (11.4 cores for 64). On substreams NVDEC is not what runs out: at 64 it is 40% busy and the run used 2.5 cores, so the limit is on the host side of this one-process path. Six CPU decoder processes reach 128 substreams on 4.7 cores.

**End to end on substreams** (`--arch cuda --stream sub --detector trt`, `results/gpu-trt-sub-*`): at 30 cameras, batch 1 processes 28.2% of frames; batch 4, 8, 16 and 32 all process 100%, with p99 45.8, 50.0, 43.7 and 39.4 ms. At batch 16, 32 cameras are sustained (p99 30.7 ms, 1.5 cores, GPU 33.8%) and 48 process 87.0%.

### 8.3 DeepStream: 30 camera substreams on one RTX 4070

The production pipeline ([deepstream.md](deepstream.md)) in its Docker Compose stack: DeepStream 7.1, nvurisrcbin with NVDEC, nvstreammux at batch 30, YOLO11n through DeepStream-Yolo as a TensorRT FP16 engine (640x640 input, built by nvinfer from `models/yolo11n.onnx`), the NvDCF tracker, nvdsanalytics, and reports over MQTT. Prometheus, Grafana and the DCGM exporter run alongside. The cameras are the same real footage as 8.1, as 30 RTSP substreams (640x360, 25 fps, H.264) from `turnstile building --cams 30` through the fault relay on port 9554. The site file comes from `turnstile site-export --host host.docker.internal --port 9554 --cams 30`.

Each row is one run of `scripts/ds_run.sh NAME POLICY STRIDE 300 60`. The script restarts the pipeline with that policy and stride. It then measures from outside the container, over 300 s after a 60 s warm-up: frame ledger deltas from the app's `/metrics`, the median over 5 s samples of the app's p99 latency (from the frame entering nvstreammux to the probe after the tracker and analytics; the RTSP jitter buffer, 200 ms, comes before it), `nvidia-smi dmon`, CPU from `/proc`, and the VM clock ratio (1.00 in every run). Outputs are in `results/ds/<name>/`.

| run | detector frames/s | processed of meant | lost upstream | p99 latency | GPU % | NVDEC % | CPU | memory, threads |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ds30-all-s1`: every frame of every camera | 750.0 | 225,661 of 225,675 | 0 | 60.6 ms | 41.5 | 12.2 | 1.79 cores | 1,827→1,875 MB, 343→343 |
| `ds30-all-s5`: every 5th frame | 150.3 | 45,184 + 180,280 skipped of 225,464 | 0 | 75.9 ms | 37.5 | 12.5 | 1.43 cores | 1,813→1,866 MB, 343→343 |
| `ds30-activity-s5`: compute follows people, no calibration | 150.3 | 45,160 + 180,230 skipped of 225,405 | 0 | 69.4 ms | 36.8 | 12.6 | 1.38 cores | 1,813→1,867 MB, 343→343 |
| `ds30-activity-cal-s5`: compute follows people, proxy calibration | 150.3 | 45,182 + 180,324 skipped of 225,508 | 0 | 77.2 ms | 37.3 | 12.6 | 1.42 cores | 1,815→1,869 MB, 343→343 |

"Processed of meant" is the ledger: every received frame was either processed or skipped on purpose; the 2-15 frame gap is the frames in flight at the window's edges. No frame was dropped or lost in any run.

![Grafana during ds30-all-s1: 30 cameras, every frame](img/grafana-30cam-all-s1.png)

What this says:

- **The headline: 30 camera substreams, every frame, on one RTX 4070, with nothing lost.** The pipeline ran 750 detector frames/s at a p99 of 60.6 ms, using 41.5% of the GPU, 12.2% of NVDEC and 1.79 CPU cores. Memory moved by 48 MB over the 300 s window and the thread count did not change. The soak (section 8.6) is the test of whether that holds under faults and over days.
- **The GPU % does not follow the detector's load.** A fifth of the detector frames (stride 5) took the GPU from 41.5% to 37.5%, not to a fifth of it. `dmon`'s SM figure is the share of time any kernel is running. NVDEC's colour conversion, the muxer's scaling and the tracker run on every decoded frame, and the desktop shares the card. Detector frames/s is the measure of saved compute that carries to a bigger site.
- **Compute follows people saves nothing when people are always in view, and it should not.** These MOT17 scenes are crowded in every frame. With no empty-scene calibration the scheduler fails open (`ds30-activity-s5`) and runs like `--policy all` at the same stride. With a calibration (`ds30-activity-cal-s5`), every camera stayed awake for the whole window (5.01 detector frames/s per camera, the stride's rate), on bitstream motion alone: the image used for these four runs was built before the tracker hold (5e7dae5), which would only keep cameras awake longer. The calibration is a proxy, because real crowded footage has no empty level to learn from: the 5th percentile of each clip's P-frame sizes, written by `scripts/site_proxy_calibrate.py`, 853 to 1,378 bytes against medians of 1,805 to 2,014. Section 8.5 puts the real-footage saving next to the simulated quiet and night figures.

### 8.4 Accuracy on real footage: DeepStream against MOT17's ground truth

MOT17 train has every person hand-labelled. Each of its seven sequences was run once through the same DeepStream app: YOLO11n FP16, NvDCF, one container per sequence. The detector's own boxes (`--det-log`) and the tracker's boxes and ids (`--box-log`) were scored with TrackEval's MOT17 protocol (`scripts/mot_score.py`; distractors, static people and reflections are not counted against the detector).

```bash
python scripts/mot17_prepare.py --mot ~/datasets/mot17det/train   # img1 -> media/mot17/<seq>.mp4, sites
scripts/mot17_run.sh all-s1 all 1                                 # also: all-s5 all 5, activity-s5 activity 5,
python scripts/mot_score.py --run results/mot17/all-s1 --mot ~/datasets/mot17det/train   # activity-cal-s5 activity 5 -cal
```

Each sequence is encoded at its native size and frame rate (H.264, CRF 23, 2 s GOP), played once (`--play-once`, not real time). Scores are in `results/mot17/<run>/score.txt` and `scores.json`, from the image at c4c0233. A first pass on the image before it (muxer live-source on for files, `results/mot17-image1/`) gave the same numbers, except `activity-cal-s5` (precision 89.4, MOTA 27.0, IDF1 39.1, 215 ID switches). Each run is scored two ways. Over **all frames**, a frame the detector skipped counts its people as missed. Over **processed frames**, only the frames the detector ran on are scored, which isolates accuracy from the stride.

| run | frames through the detector | det recall | det precision | MOTA | IDF1 | HOTA | ID switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all-s1`: every frame | 100% | 38.2 | 89.6 | 33.2 | 44.6 | 37.0 | 382 |
| `all-s5`: every 5th frame, processed frames | 20.2% | 38.3 | 89.6 | 26.8 | 38.0 | 31.7 | 326 |
| `activity-s5`: no calibration, processed frames | 20.2% | 38.3 | 89.6 | 26.8 | 38.0 | 31.7 | 326 |
| `activity-cal-s5`: proxy calibration, processed frames | 17.5% | 38.4 | 89.5 | 27.1 | 39.2 | 32.4 | 216 |
| `all-s5`, all frames | 20.2% | 7.7 | 89.6 | 5.4 | 9.5 | 6.7 | 326 |
| `activity-cal-s5`, all frames | 17.5% | 6.6 | 89.5 | 4.6 | 8.5 | 5.9 | 216 |

Per sequence, every frame (`all-s1`):

| sequence | camera | det recall | det precision | MOTA | IDF1 | HOTA |
|---|---|---:|---:|---:|---:|---:|
| MOT17-02 | static, street, 1080p30 | 24.5 | 88.0 | 20.9 | 32.3 | 30.6 |
| MOT17-04 | static, high, crowded, 1080p30 | 32.7 | 96.3 | 31.2 | 44.4 | 36.9 |
| MOT17-05 | moving, 640x480 14 fps | 63.4 | 79.6 | 46.2 | 60.8 | 43.7 |
| MOT17-09 | static, 1080p30 | 67.2 | 86.1 | 57.2 | 56.3 | 46.2 |
| MOT17-10 | moving, dark street, 1080p30 | 42.4 | 86.2 | 35.5 | 40.6 | 32.0 |
| MOT17-11 | moving, 1080p30 | 61.7 | 88.1 | 53.7 | 59.5 | 50.4 |
| MOT17-13 | moving, 1080p25 | 30.7 | 89.6 | 23.7 | 34.3 | 26.9 |

What this says:

- **The detector is precise and misses small and occluded people.** 89.6% of its boxes are real people, but it finds 38.2% of the labelled ones. The misses are concentrated where people are small or hidden: MOT17-02 and -04 (24.5% and 32.7%) against MOT17-09 at 67.2%. The pipeline is not losing them. The Python path's own check on 88 to 175 frames of the same footage, with the same model and confidence threshold (`scripts/detector_recall.py`, `results/recall/`), found 22.6% on MOT17-02, 30.1% on MOT17-04 and 62.4% on MOT17-09. Of the people at least half visible it found 49.9%, 48.2% and 87.4%. YOLO11n at a 640 px input is the limit. A larger model, or a higher input resolution for high-mounted cameras, is the lever, and costs GPU that section 8.3 shows is available.
- **Footfall needs people at doors, not every person in every frame.** A door count misses a person only if the tracker never holds them across the line. That is a property of the camera's placement over the door, not of MOT17's wide street scenes. The rendered-footage counts in section 6 measure that part. They are labelled as rendered, because the detector there is a sensor model, not YOLO.
- **Compute follows people kept accuracy where it ran, and ran less.** With the proxy calibration the detector ran on 17.5% of frames instead of 20.2%, 13% fewer, mostly on the moving-camera sequences (MOT17-10: 13.3%, -11: 15.1%). On the frames it did run, recall, MOTA, IDF1 and HOTA match or beat stride 5, with fewer ID switches (216 against 326). This image includes the tracker hold (5e7dae5). Without a calibration the run is identical to `--policy all`, frame for frame, as designed.
- **Skipping frames costs tracking, not detection.** At stride 5, recall per processed frame is unchanged (38.3 against 38.2), but MOTA on processed frames falls from 33.2 to 26.8 and IDF1 from 44.6 to 38.0. The tracker sees each person move five times as far between updates, and the moving-camera sequences suffer most (MOT17-13: MOTA 7.8 against 23.7). For static building cameras and people walking at 1.4 m/s, 5 fps is enough to count. For tracking through crowds it is not free.

### 8.5 `--policy all` against `--policy activity`: what compute-follows-people saves

The honest number comes from real footage through DeepStream. Real footage of these scenes is busy all the time, so the saving there is small. The large savings are in quiet and night hours, and those are measured only in simulation, because there is no real empty footage to run.

**Real footage, DeepStream (measured):**

| footage | detector frames, `all` stride 5 | detector frames, `activity` | saved | accuracy where the detector ran |
|---|---:|---:|---:|---|
| MOT17 train, 7 sequences, proxy calibration, tracker hold (section 8.4) | 20.2% of frames | 17.5% | 13% | same or better: MOTA 27.1 / IDF1 39.2 / HOTA 32.4 against 26.8 / 38.0 / 31.7 |
| 30 relay cameras, crowded MOT17 clips, proxy calibration (section 8.3) | 150.3 frames/s | 150.3 frames/s | 0% | not scored (no ground truth through the relay) |

GPU %: on the 30-camera runs, 37.5 for `all` and 37.3 for `activity`, so no saving. The MOT17 scoring runs play files flat out, so their GPU % does not mean anything and was not recorded. Footfall cannot be scored on real footage here: MOT17 has no doors, and its labels are per frame, not counts. WILDTRACK has no doors either, but its people cross a calibrated floor in 7 views: section 8.7 scores the count of people on that floor.

**Simulated quiet and night hours (schedule-eval, section 6; a sensor model on rendered video, not YOLO):** with the tracker holding cameras awake, the detector ran on 94% of the standard pipeline's frames when busy, 66% when quiet and 25% at night. The footfall error was +3.5% against +9.3% for the standard pipeline when busy (86 people), and 0 in both when quiet (13) and at night (2). These are the figures to quote for off-peak savings, labelled as simulated.

**DeepStream on the rendered scenes: a consistency check, not a saving.** The same rendered clips were played in real time through DeepStream (`scripts/ds_render_run.sh render-<traffic>-<policy> results/schedule-<traffic> <policy> 5`, `results/ds/render-*`). YOLO finds none of the rendered people, so the tracker never holds a camera awake, and the activity policy runs on motion alone. That makes it look cheaper than it would with people being tracked, and every footfall estimate is 0. What the runs do show is that DeepStream's gate skips the frames the simulation says motion-only scheduling would skip:

| traffic | detector frames/s, `all` | `activity` (share) | schedule-eval, activity only (share) | GPU %, `all` → `activity` | frames lost |
|---|---:|---:|---:|---:|---:|
| busy | 45.0 | 41.4 (92%) | 94% | 45.8 → 37.6 | 0 |
| quiet | 45.0 | 24.1 (54%) | 54% | 37.6 → 20.6 | 0 |
| night | 45.0 | 7.3 (16%) | 19% | 35.2 → 8.9 | 0 |

So the gate behaves in DeepStream as simulated. The GPU % drop on the quiet and night rows is an upper bound on the saving, not the saving: with people tracked, cameras would stay awake longer, as in the "activity + tracks" rows of section 6.

### 8.6 Soak: 30 cameras for an hour under injected faults

`scripts/ds_soak.sh NAME 1 30 all 1` runs the compose pipeline on 30 relay cameras (the six MOT17 clips of 8.3, every frame, stride 1) while `turnstile soak` fires a seeded fault schedule through the relay: 19 faults in the hour, the same schedule in every 1-hour run. They are link cuts, frozen links, throttling, added latency and camera power-cycles (the camera's process is killed and restarted), on one or three cameras at a time, with a fault-free first minute. The soak samples the pipeline's `/metrics` every 10 s and charges every lost frame to a fault running on that camera, or to the start-up minute, or calls it unexplained. It also counts restarts and fits memory, threads and file handles over the run after its first 10 minutes. `MEAN_GAP=20 scripts/ds_soak.sh NAME 0.34 30 all 1` is the same with a fault every 20 s on average: 50 faults in 20 minutes. Results are in `results/soak/<name>/` (`report.json`, `snapshots.jsonl`, `events.jsonl`, `vm.txt` with the VM's boot id at both ends, `clock-*.txt`).

Each run found something, and each fix is in the next run:

| run | code | received / processed | lost: all / start-up / unexplained | restarts | memory after 10 min | threads, files | p99, max |
|---|---|---:|---:|---:|---|---|---:|
| `soak-1h-30cam` | before 08f6094 | 2,670,146 / 2,669,086 | 8,917 / 3,091 / **236** | 0 | 1,921→2,191 MB, **330 MB/h** | 343→339, 245→238 | 96.4 ms |
| `soak-1h-30cam-fixed` | 08f6094 | 2,663,702 / 2,662,985 | 8,799 / 3,022 / **194** | 0 | 1,878→1,915 MB, 52 MB/h | 343→339, 245→238 | 95.5 ms |
| `soak-1h-30cam-v3`, cut at 3,453 s | 9ba5776 | 2,558,825 / 2,560,902 | 6,207 / 2,022 / 0 | 0 | 1,884→1,931 MB, 57 MB/h | 343→343, 243→245 | 97.2 ms |
| `storm-20m-30cam`, 50 faults | 9ba5776 | 841,747 / 868,728 | 45,877 / 374 / 610 | 0 | (10 min only) | 343→343, 245→245 | 99.7 ms |
| `storm-20m-30cam-v2`, 50 faults | 891d120 | 871,028 / 868,918 | 17,015 / 0 / 0 | 0 | (10 min only) | 343→343, 245→245 | 92.8 ms |
| `soak-1h-30cam-v4`, cut at 2,752 s | cfce7a4 | 2,046,947 / 2,045,805 | 965 / 4 / 0 | 0 | 1,882→1,921 MB, 52 MB/h | 343→343, 245→245 | 92.2 ms |
| `soak-1h-30cam-v5` | 0b334dc | 2,678,850 / 2,677,036 | 947 / 0 / 0 | 0 | 1,886→1,926 MB, 55 MB/h | 343→339, 245→238 | **9,496 ms**; 94.5 ms without the clock step |
| `check-latency-meter`, 10 min | 038701a | 451,253 / 450,896 | 74 / 0 / **13** | 0 | (10 min only) | 343→343, 245→245 | 93.6 ms |
| **`soak-1h-30cam-v6`** | cac328c | 2,678,713 / 2,676,928 | 959 / 3 / **0** | **0** | 1,883→1,933 MB, 66 MB/h | 343→339, 245→238 | 96.9 ms |

What was found and fixed:

- **Memory grew 330 MB an hour** in the first run. The live app's cross-camera fusion kept every identity's history and every closed track, and the door counter kept a side for every identity it had seen. In 72 hours that is about 24 GB. Fixed in 08f6094 (the app keeps only live state; a test walks 600 people through and checks nothing is retained); the next run grew 52 MB/h, in steps, not a ramp.
- **One camera coming back cost the other 29 frames**: 236 and 194 unexplained frames, all in the 10 s after a power-cycled camera reconnected, spread over every other camera (up to 17 frames per camera over a run). The second run was on a quiet machine with the same schedule, so it was not load from other work. nvurisrcbin drops what a pipeline stall leaves in its jitter buffer (`drop-on-latency`, on by default), and a reconnect (a new RTSP session and NVDEC decoder) stalls the pipeline for longer than the buffer's 200 ms. Off since 9ba5776: `soak-1h-30cam-v3` lost nothing outside its fault windows.
- **The ledger miscounted frames on congested links.** A throttled camera processed more frames than it had received (cam29 in `soak-1h-30cam-v3`: 1,856 more; the whole storm run: 26,981 more). `scripts/ds_ledger_probe.sh` traced every buffer at the counting parser, at NVDEC and after the tracker on 9 cameras, one throttled to 0.3 Mbit/s for 60 s (`results/ledger/`). The parser handed over 761 of that camera's frames with no timestamp, which the probe skipped, and the jitter buffer stamped the rest by arrival, so frame numbers jumped and repeated. The ledger counted 1,167 frames lost where 541 were missing (frames short of an untouched camera). Fixed in 891d120: every buffer is a received frame, and a hole in the numbering counts as lost only if nothing has filled it 10 s later. The live re-run counted 475 lost against 417 missing; the camera given 300 ms of extra latency went from 120 false losses to 0. Loss in the first two rows and the first storm is on the old ledger: received too low and lost too high under throttling. The storm's 45,877 lost frames became 17,015 on the same schedule.
- **Late confirmation needs a later deadline.** With loss confirmed 10 s late, the storm re-run had 309 frames on three cameras land 15-28 s after a fault on that camera ended, past the soak's 15 s allowance. A fault's window now runs 25 s past its end (0b334dc). The table's storm-v2 row is re-scored with it (`report-rescored.json`); its first report had 309 unexplained.
- **A leftover pipeline was sampled as this run's.** In `-fixed` and `-v3` the soak's first sample came from the previous run's container, restarted after its cameras had gone (its `start_time` precedes the run's own pipeline, and its p99 read 4.7 s and 5.0 s). The raw reports count that as a restart. The rows above are re-scored without that one sample (`report-clean.json`, `report-partial-clean.json`), and since cfce7a4 the script removes the old container first.
- **Two runs were cut short by the PC being shut down**: `-v3` at 18:49 UTC on 4 December, from the Start menu, and `-v4` at 06:15 UTC on 5 December, from the power button or the sign-in screen ([gpu-4070.md](gpu-4070.md) has the event logs). Their rows are scored from the samples they have (`report-partial-clean.json`, `report-partial.json`). `-v4` is the first 1-hour run with all the fixes: every lost frame in its 46 minutes and 16 faults is charged to a fault, apart from 4 at start-up.
- **A clock step read as latency.** `-v5` ran the full hour with nothing unexplained and no restart, but one 10 s sample read a p99 of 9,496 ms. In that sample the soak's wall clock moved 9.45 s further than its monotonic clock, and every camera processed its usual 250-256 frames. The host's time service had stepped the clock 9,446 ms forward at 08:05:57 UTC (System log: Time-Service 35, Kernel-General 1), because the host came back from the morning's hibernation that far behind, and the VM's clock followed. The pipeline measures latency from nvstreammux's wall-clock stamp to the analytics probe, so every frame in flight across the step read 9.4 s late. Fixed in 038701a: the meter watches wall minus monotonic time, counts steps (`turnstile_clock_steps`) and leaves out the next 5 s of frames. Without that one sample, `-v5`'s worst p99 was 94.5 ms and its median 61.8 ms. A 10-minute check on the new meter read 61-65 ms with no step.
- **An untouched camera was charged lost frames.** In that check, cam21, with no fault on it, received the same 15,106 frames as cam01 and was charged 13 lost, one every 20-60 s, all unexplained. A frame stamped early takes the number of the frame before it; with no hole open the ledger counted it and kept nothing, so when its own number opened as a hole a frame later, the hole was never filled. Fixed in cac328c: such a frame waits 10 s, like a hole, and fills one hole that opens in that time. A traced 30-camera probe (`CAMS=30 scripts/ds_ledger_probe.sh early-30cam 600`) did not show the pattern in its 10 minutes; replaying it and the four throttle probes through the new ledger gives the same counts as the old on every camera, so the rule changes nothing where it is not needed.

**`soak-1h-30cam-v6` is the run on all of it** (cac328c, image rebuilt from that commit): the full hour, 19 faults, every lost frame charged to a fault except 3 at start-up, no restart, the same VM boot at both ends, no sample with a p99 over 150 ms and no clock step. Memory rose 50 MB after the first 10 minutes (a 66 MB/h fit; 52-66 MB/h in every 1-hour run since the fusion fix): 30 MB of it in steps while cameras dropped and reconnected after cuts and reboots, the rest in increments under 2 MB per 10 s sample. Whether it levels off is what the 72-hour run is for.

Start-up loss is the first minute, while 30 RTSP sessions connect and the engine loads; it is reported on its own, and since the ledger fix it has been 0 (storm), 4 frames (`-v4`), 0 (`-v5`) and 3 (`-v6`). Down and power-cycle faults show up mostly as reconnects: the outage is a camera off the air, which the ledger does not count as frames lost.

#### The 72-hour run, stopped at 20.3 hours by a host shutdown

```bash
DROP_ON_LATENCY=0 MEAN_GAP=120 scripts/ds_soak.sh soak-72h-30cam 72 30 all 1      # the same code and image as -v6
python scripts/soak_charts.py --run results/soak/soak-72h-30cam --ps results/soak72-ps.jsonl \
    --gpu results/soak72-gpu.csv --clock results/soak72-clock.txt --out docs/img/soak-20h
```

The run started at 10:21 UTC on 5 December and ran until Windows was shut down at 06:41 UTC on the 6th, 20.3 hours in (below). Every number here is from the second command, which reads only what the run and its loggers wrote (`results/soak/soak-72h-30cam/summary.txt`). Alongside the soak, a sampler logged each process group's memory every 10 minutes (`ps`, niced), `nvidia-smi` logged the GPU every 60 s, and the VM clock was checked against the host every 30 minutes.

| `soak-72h-30cam` | 20.3 of 72 hours |
|---|---|
| faults | 608, with 413 camera reconnects |
| received / processed | 54,430,986 / 54,419,602 (99.56%) |
| lost: all / start-up / outside a fault window | 230,581 / 0 / **80** (bandwidth faults 227,740) |
| restarts | **0**: one pipeline process (start time 1796466094.52) in all 7,312 samples |
| memory after 10 min | 1,883 → 2,645 MB; 78, 36, 15 and 12 MB/h in hours 0-6, 6-12, 12-18 and 18-20 |
| threads, files | 343 → 343, 245 → 245 |
| p99 | median 61.9 ms, max 176.4 ms; over 100 ms in 3 of 7,307 samples |
| GPU | 1,214 readings, max 60.5 °C |
| clock | 41 checks, VM/host rate 0.9994-1.0046; 0 clock steps counted by the pipeline |

![Memory over the 20.3 hours](img/soak-20h-memory.png)
![p99 latency over the 20.3 hours](img/soak-20h-p99.png)
![Faults and lost frames over the 20.3 hours](img/soak-20h-faults-loss.png)
![GPU temperature over the 20.3 hours](img/soak-20h-gpu-temp.png)

- **One pipeline process throughout.** `docker inspect` at 3.7 hours read StartedAt 10:21:34.94 UTC and RestartCount 0, and `process_start_time_seconds` was 1796466094.52 in every sample from the first (10 s in) to the last (`results/soak-72h/evidence-start.txt`). RestartCount alone proves nothing: after the shutdown Docker started the container again with a new StartedAt (09:05:19 UTC) and RestartCount still 0, because a restart by the daemon's own start is not counted. The process start time is the evidence.
- **Memory slowed but had not stopped.** 78 MB/h in the first 6 hours, 12 MB/h in the last. Only the DeepStream app grew (34 MB/h over the run); the 30 camera emulators, mediamtx and the relay together grew under 1 MB/h. 255 of the 762 MB came in 8 steps of 26-53 MB, and 5 of them followed, within a minute, a throttle on all 30 cameras at once at 0.26 Mbit/s or less: 5 of the 6 such throttles left a step, none of the 10 milder ones (0.34-0.50 Mbit/s) did, and 3 steps had no throttle near them. Memory that grows when every camera backs up at once and is not given back fits a buffer pool that grows to the worst backlog. That is a reading of the timing, not a measurement of the buffers. The rerun's memory split (below) shows the growth is all heap, not shared or file-backed memory, but not yet which allocation.
- **80 frames outside a fault window, all just after a fault on the same camera.** 71 of them were booked 31-59 s after a stall on that camera ended (67 on cam28 after a 12.3 s stall), the rest 26-60 s after a throttle or stall. The window allows 25 s. A hole counts as lost once the camera's newest frame number is 10 s past it, which is 10 s of video, not 10 s on the clock. On cam28 the frames received per 10 s stayed at 256-259 through its stall, and the stall showed at the ledger 44-54 s after it began, as 408 frames in one sample and 110 in the next. So the frames were held for tens of seconds somewhere between the relay and the counting parser, and the loss was booked after the window closed. The packet trace (`scripts/ds_ledger_probe.sh`) that would show where needs the GPU, so it comes after the rerun. The window has not been widened to absorb this. The p99 is measured from the muxer's stamp, so a frame held upstream of the muxer does not show in it.
- **The stop was a Windows shutdown, not the pipeline.** At 06:41:13 UTC two apps tried to veto a shutdown (Winsrv 10001), winlogon logged the user off and asked for the power transition (Winlogon 7002, Kernel-Power 187), and Kernel-Power 42 shows a shutdown carried out as hibernation (Fast Startup). The VM's journal ends in an orderly poweroff at 06:41:24, and the host was back at 08:01 UTC. The power button was set to do nothing for this run. The GPU was at 56.7 °C a minute before. The run has no end line in `vm.txt` and no `report.json`; it is scored from its samples (`report-20h-partial.json`), and the System log for the run is in `results/soak72-system.evtx`. [gpu-4070.md](gpu-4070.md) has this and the two earlier shutdowns.

#### The 72-hour rerun, stopped by choice at 32.7 hours

```bash
DROP_ON_LATENCY=0 MEAN_GAP=120 scripts/ds_soak.sh soak-72h-30cam-r2 72 30 all 1   # same code and image as above
python scripts/soak_charts.py --run results/soak/soak-72h-30cam-r2 --ps results/soak-72h-r2/ps.jsonl \
    --gpu results/soak-72h-r2/gpu.csv --clock results/soak-72h-r2/clock.txt --out docs/img/soak-33h
```

The rerun started at 09:25 UTC on 6 December and was stopped at 18:05 UTC on the 7th, 32.7 hours in, by the machine's owner's decision. Nothing had failed. The numbers are from the second command (`results/soak/soak-72h-30cam-r2/summary.txt`). This run also logged the app's own memory split from `/proc/PID/status` every 10 minutes and its `smaps_rollup` every hour (`results/soak-72h-r2/ps.jsonl`, `smaps.txt`).

| `soak-72h-30cam-r2` | 32.7 of 72 hours |
|---|---|
| faults | 972, with 701 camera reconnects |
| received / processed | 87,390,269 / 87,369,787 (99.45%) |
| lost: all / start-up / outside a fault window | 465,746 / 0 / **12** (bandwidth faults 461,804) |
| restarts | **0**: one pipeline process (start time 1796549108.65) in all 11,750 samples |
| memory after 10 min | 1,881 → 2,873 MB; 75, 43, 15, 10, 27 and 11 MB/h in hours 0-6, 6-12, 12-18, 18-24, 24-30 and 30-32.7 |
| threads, files | 343 → 343, 245 → 245 |
| p99 | median 61.8 ms, max 108.5 ms; over 100 ms in 4 of 11,745 samples |
| GPU | 1,960 readings, max 61.6 °C; the temperature guard (warn at 75 °C) logged no warning |
| clock | 65 checks, VM/host rate 0.9993-1.0103 (one reading of 1.0103 at 13:25 UTC on the 6th, the next 1.0001); 0 clock steps counted by the pipeline |

![Memory over the 32.7 hours](img/soak-33h-memory.png)
![p99 latency over the 32.7 hours](img/soak-33h-p99.png)
![Faults and lost frames over the 32.7 hours](img/soak-33h-faults-loss.png)
![GPU temperature over the 32.7 hours](img/soak-33h-gpu-temp.png)

- **One pipeline process throughout.** `docker inspect` at the start and just before the stop read the same StartedAt (09:25:08.77 UTC) and RestartCount 0, and `process_start_time_seconds` was 1796549108.65 at both ends and in every sample (`results/soak-72h-r2/evidence-start.txt`, `evidence-end.txt`). The VM's boot id is the same on both lines of `vm.txt`.
- **Memory is still growing, more slowly, and all of it is heap.** The app's anonymous memory went from 1,231 to 2,193 MB, while its file-backed memory stayed at 231 MB and its shared memory at 406 MB (`/proc` every 10 minutes; `smaps_rollup` agrees: Anonymous 1,231 → 2,193 MB, File 228 MB, Shmem 406 MB, Swap 0). The rate fell from 75 to 10 MB/h by hour 24, then rose to 27 MB/h in hours 24-30, when three steps landed. It has not levelled off in 32.7 hours.
- **The steps follow hard throttles on every camera, as in the first run.** 13 steps of 25-47 MB made 391 of the 992 MB. 8 of the 12 throttles on all 30 cameras at under 0.3 Mbit/s left one within two minutes; the 4 that did not lasted 26-38 s (one of 22 s did leave a step). None of the 16 throttles at 0.31-0.50 Mbit/s did. 5 steps had no such throttle near them. Both runs agree, so the next step is to find what allocates when every camera backs up at once.
- **12 frames outside a fault window, each just after a fault on the same camera:** one each on cam01 and cam24, 40-50 s after a 5.5 s stall; one each on six cameras 26-46 s after a 14.1 s throttle; 2 on cam16 51-61 s after a 49.1 s throttle; 2 on cam10 29-39 s after an 8.7 s stall. The same late booking as in the first run, which had 80 such frames in 20.3 hours.
- **How it was stopped.** The soak process was sent SIGTERM (it ignores SIGINT as a background job), its cameras with it, and `report.json` was written from the samples, as the temperature guard would have done (`results/soak-72h-r2/stop_r2.sh`, `STOPPED_BY_USER.txt`). `ds_soak.sh` then exited under `set -e` without its end steps, so its pipeline log, the clock check and the `vm.txt` end line were saved by hand two minutes later from the stopped container (`after_r2.sh`).

Neither 72-hour attempt reached 72 hours: the first was stopped by a Windows shutdown at 20.3 hours, the second by choice at 32.7.

### 8.7 Counting people once across real cameras: WILDTRACK

WILDTRACK (EPFL CVLab and IDIAP) is 7 overlapping, calibrated 1920x1080 views of one public square: 400 frames annotated at 2 fps, 313 people, 23.8 in the annotated 12 x 36 m area at a time on average, each with a floor position and a box in every view that sees them. It tests what a building needs from fusion: one person seen by several cameras counted once.

```bash
python3 -I scripts/wildtrack_unzip.py ~/datasets/Wildtrack_dataset_full.zip extract ~/datasets/wildtrack
python scripts/wildtrack_eval.py detect --root ~/datasets/wildtrack/Wildtrack_dataset --out results/wildtrack --device 0
python scripts/wildtrack_eval.py score  --root ~/datasets/wildtrack/Wildtrack_dataset --out results/wildtrack
```

YOLO11n (the weights the DeepStream engine is built from, here through ultralytics at 640 px, confidence 0.25) runs on every view; each box's foot point goes to the floor through that view's calibration, each camera is tracked on its own, and the tracks are fused by floor position, as in the live app. The floor is scored with a 1 m match, WILDTRACK's convention. The same chain on the annotated boxes separates detector misses from tracking and fusion errors. Before scoring, each annotated floor position is projected into each view: it lands a median 2.4-15.5 px from the bottom of its box, so the calibration and the grid convention are right. `results/wildtrack/scores.json` has everything below.

| detections | MODA | MOTA | IDF1 | HOTA | ID switches | identities, for 313 people | people per frame: error, bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| annotated boxes | 0.833 | 0.823 | 0.799 | 0.656 | 87 | 226 | 1.38, -0.66 |
| YOLO11n, 640 px | 0.354 | 0.321 | 0.517 | 0.322 | 315 | 188 | 4.22, +3.31 |
| YOLO11n, 1280 px | 0.073 | 0.034 | 0.501 | 0.297 | 363 | 234 | 13.65, +13.28 |

Per view, YOLO11n at 640 px finds 52.4% of the annotated people (IoU >= 0.5; 35.3% in C6, the most crowded view, to 75.8% in C7). Of its detections standing inside the annotated area, 74% are annotated people (56% of all detections: people outside the area are not annotated). At 1280 px (`--imgsz 1280`, `results/wildtrack-1280/`) it finds 65.7%, at 66.8% precision inside the area.

- **Fusion does its job when the detections are right.** On the annotated boxes the chain tracks the square at MOTA 0.82 and counts the people in it to within 1.4 of 23.8 per frame. Counting camera by camera would have reported 1,485 people (the confirmed per-camera tracks) against 313.
- **The detector is the gap**, as on MOT17 (8.4). At 640 px it misses half the people in each view, and a box cut off by someone in front puts the foot point in the wrong place on the floor, which shows as extra people (+3.3 per frame).
- **More boxes made the floor worse.** At 1280 px the detector found a quarter more people per view, and the floor count went from 3.3 to 13.3 people too many per frame (MOTA 0.32 to 0.03). Fusion is by position: a box whose foot point lands away from every other view's becomes a person of its own. For counting on a floor, where a box's bottom lands matters as much as finding the box.
- Both chains end with fewer identities than people (226 and 188 against 313): people seen only briefly at the edge of the area never get one, and position alone at 2 fps hands some identities from one person to another (87 and 315 switches).

## Next

1. A full 72 hours (the two attempts stopped at 20.3 and 32.7): first find what allocates heap when every camera is throttled at once, and trace where frames wait after a stall (`CAMS=30 scripts/ds_ledger_probe.sh`), then run the soak to the end.
2. Detection for the floor (sections 8.4 and 8.7): recall on small and occluded people, and a foot point that survives occlusion (from the visible part of the body, or checked against the other views before fusion), since on WILDTRACK more boxes alone made the count worse. Measured against the GPU headroom in section 8.3 and scored on MOT17 and WILDTRACK.
3. Nightly recount on real recordings, to give the audit bands real data.
