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

`scripts/bench_schedule.sh`: the atrium rendered through all 9 cameras as VBR H.264 substreams (640x360, CRF, 2 s GOP: how recorders encode them), with people drawn at the right size and depth order and ground truth kept per frame. Each policy sees only the compressed packet sizes when deciding what to decode and what to show the detector; tracking and fusion then run on the frames it chose. Three traffic levels, 6 minutes each after a 4-minute warm-up:

| traffic | policy | frames decoded | frames to detector | HOTA | IDF1 | MOTA | footfall error |
|---|---|---:|---:|---:|---:|---:|---:|
| busy, 15/min | standard (every 5th frame) | 100% | 20% | 0.543 | 0.680 | 0.810 | +4.7% |
| | **activity + tracks** | 94% | 18.7% | 0.520 | 0.656 | 0.808 | +1.2% |
| quiet, 3/min | standard | 100% | 20% | 0.766 | 0.909 | 0.951 | 0% |
| | activity only | 50% | 10.6% | 0.763 | 0.940 | 0.887 | 0% |
| | **activity + tracks** | **63%** | **13.1%** | **0.799** | **0.949** | 0.947 | 0% |
| night, 0.5/min | standard | 100% | 20% | 0.837 | 0.991 | 0.982 | 0% |
| | activity only | 13% | 3.8% | 0.716 | 0.904 | 0.824 | 0% |
| | **activity + tracks** | **19%** | **5.1%** | 0.835 | 0.987 | 0.975 | 0% |
| any | keyframes only | 2% | 2% | 0.04-0.07 | 0.08-0.13 | 0.05-0.07 | -99% |

The bitstream activity signal, against "someone is in view": 97-100% of occupied frames caught at 90-93% precision; median wake-up latency 0 s, p90 under 1.6 s.

What this says:

- **Detector load follows occupancy, not camera count**: about the same as the standard pipeline when the building is busy, 65% of it when quiet, 26% at night, at the same footfall accuracy and within 0.01-0.03 HOTA. For a box sized for peak hours, the off-peak headroom is where nightly recounts and model work can run.
- **Motion alone is not enough.** People standing still (queues, browsing) barely change the bitstream, so motion-only scheduling lets their camera sleep and their tracks fragment (night HOTA 0.716). Letting the tracker keep a camera awake while it holds someone fixed it (0.835).
- **Sleeping cameras make fewer mistakes.** In the quiet scenario, tracking was better than the standard pipeline (IDF1 0.949 vs 0.909), most likely because a camera that is not running the detector on an empty floor cannot produce false positives there.
- **Calibrate when empty, fail open otherwise.** The first version learned each camera's idle level online and caught 18% of occupied frames: in a busy building, cameras never see an empty scene, and busy became the baseline. Each camera now learns its empty-scene frame size while the building is closed; without that calibration it stays fully active.
- **Keyframes alone are useless for counting** (0.5 fps loses nearly everyone), which is why waking mid-GOP decodes the held-back packets instead of waiting for the next keyframe.

Caveats: the rendered people are flat shapes on a textured floor and the noise model is simple, so absolute frame sizes differ from a real camera; the activity detector only relies on the ratio to the camera's own empty level. The next check is the same experiment on real recordings re-encoded as VBR (WILDTRACK), and in DeepStream on the GPU, where the saving shows up as detector batch occupancy and GPU utilisation.

## 7. Audited numbers

`turnstile audit --live reports.jsonl --recount recount.jsonl`: the DeepStream app re-runs the day's recordings overnight with `--policy all`, and each live 15-minute report is published with the p90 relative difference between live and recount over recent days, plus its bias. This measures what live shortcuts cost (scheduling, a camera stalled live but recorded fine); the detector's own error is measured against ground truth. Built and unit-tested; it needs real recordings to produce bands.

## 8. Results on an RTX 4070

Ryzen 9 9950X3D (28 threads visible to WSL), RTX 4070 12 GB, Windows 11 with WSL2 Ubuntu 24.04 (kernel 6.18.58), driver 621.40. Python stack: torch 2.15.0 (CUDA 13.2), torchvision 0.29.2, TensorRT 11.5.0.63, ultralytics 8.4.226, PyAV 19.0.2. Profilers: Nsight Systems 2026.5.2, py-spy 0.4.4, sysstat `pidstat`. The GPU also drives the Windows desktop: with nothing running, `nvidia-smi` reads 10.4% SM (`results/gpu-idle-before.json`), and every GPU % from `nvidia-smi dmon` below includes that. The Nsight "GPU busy" figures count only this process's kernels and copies.

Footage is real: six MOT17 static-camera sequences (01, 02, 03, 04, 08, 09; CC BY-NC-SA 3.0, kept in `media/`, not committed), re-encoded as 1080p25 H.264 at ~2.7 Mbit/s main streams and 640x360 substreams, each served as its own RTSP camera; camera *i* plays sequence *i* mod 6 (`sim/building.py`). Rendered footage is used only for the scheduler and counting logic.

### 8.1 The posting's problem: behind at eight streams, GPU mostly idle

The trial runbook ([trial-runbook.md](trial-runbook.md)) says to measure the existing pipeline at 4 and 8 streams, profile it, fix the first bottleneck the profile names, re-measure, and repeat. Here the "existing pipeline" is `--arch naive` (`turnstile/pipeline/naive.py`), written the way such pipelines usually start: each camera thread decodes on the CPU, converts to BGR, and calls Ultralytics YOLO11n (PyTorch, 640 px) on that one frame. Each frame is uploaded to the GPU on its own and its results are copied back, and every frame's Python runs under one GIL.

Every stage was run with `scripts/bench_stage.sh NAME CAMS [args]`, which wraps `turnstile sweep --cams CAMS [args] --clip <6 MOT17 main clips> --sub-clip <their substreams> --duration 45 --warmup 15` with `nvidia-smi dmon -s ucm -d 1` alongside. Each profile was taken with `scripts/profile_stage.sh NAME CAMS [args]`: `nsys profile -t cuda,nvtx,osrt --delay 25 --duration 20` on one run, then on a second run `pidstat -u -t`, `py-spy record` of all threads and of only the GIL holder (`--gil`), and three `py-spy dump`s. Outputs are in `results/A/<stage>/` and `results/profiles/`; `scripts/analyze_profile.py` reduces each profile to `<name>-summary.txt`.

**Before: the naive pipeline** (`--arch naive --detector yolo --weights yolo11n.pt --size 1920x1080`):

| streams | frames/s offered | processed | lag at end | p99 latency | GPU % (dmon) | CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 100 | 69.5 fps | 13.0 s | 12.8 s | 37.3 | 2.5 cores |
| 8 | 200 | 45.6 fps | 20.8 s | 23.1 s | 36.2 | 2.5 cores |

It falls behind at four streams, and adding four more makes it process *fewer* frames. The camera clock runs on while the readers block, so the RTSP buffers fill and frames are lost upstream (611 at 4 streams, 700 at 8, counted by the ledger). The GPU reads 36% in `nvidia-smi`, 10.4 points of which are the desktop.

What the 8-stream profile says (`results/profiles/a0-naive-summary.txt`):

- **Nsight Systems:** the GPU is busy 21.2% of the 20 s window. 16,242 kernels/s at a mean of 12.8 µs each, about 360 kernel launches per frame. `cudaLaunchKernel` is 81% of CUDA API time. Host-to-device copies are only 32 MB/s, so the copies are not the problem.
- **py-spy:** 87.6% of all samples are inside `YoloDetector.__call__` → `Model.predict`, and the thread holding the GIL is in PyTorch module code (`Conv2d._conv_forward`, `silu`, `C2f.forward`) 85.8% of the time. Decode and colour conversion are about 1 ms each per frame.
- **pidstat:** eight camera threads at 27-32% CPU each, 249% in total. None is pinned, but together they add up to one GIL.

So the bottleneck is batch-1 PyTorch inference whose CPU launch overhead runs under one GIL. The GPU sits idle between hundreds of tiny kernels, waiting for Python to launch the next one. CPU decode is not the problem yet. The 200 ms of timeline below shows it: sparse kernel slivers on the GPU row, and four of the eight camera threads launching CUDA calls in turn.

![Nsight Systems, naive pipeline at 8 streams: 200 ms](img/nsys-naive-8cams.png)

**The fixes, one at a time.** Each row is one change, re-measured at 4, 8, 16 and 30 streams. "Sustained" means the largest of those counts with ≥ 99.9% of frames processed and nothing lost upstream. The 30-stream columns show where the next limit appeared.

| stage | change (commit) | sustained | 8 streams: p99 / GPU % | 16 streams: processed | 30 streams: processed of 750 fps, p99, GPU %, NVDEC %, CPU | next bottleneck, from the profile |
|---|---|---:|---|---:|---|---|
| a0 | naive baseline (9819a3f) | none | 23.1 s / 36.2 | – | – | batch-1 PyTorch launches under the GIL |
| a1 | one batching worker: `--arch threads --batch 16 --workers 1`; detector warmed before the cameras start (6c1a477), after a first run caught the worker still importing torchvision under GIL starvation | 8 | 220.2 ms / 37.6 | 0.7% | 0 fps | at 16: camera threads hold the GIL in 83.5% of samples, in PyAV's demux call; GPU busy 3.7% (`a1-batch-16cams`) |
| a2 | stop PyAV's read timeout from taking the GIL on every socket read (522f6a1) | 16 | 34.0 ms / 37.6 | 100% | 397.5 fps, 225 ms, 35.2, –, 5.4 cores | the one worker thread pinned at 87% CPU on CPU decode, colour conversion, letterbox and NMS (`a2-gil-30cams`) |
| a3 | NVDEC decode: `--hwaccel cuda` | 16 | 33.3 ms / 38.1 | 99.9% | 378.6 fps, 242 ms, 45.5, 66.7, 6.6 cores | decoded frames downloaded to the host at 2.3 GB/s for CPU colour conversion; the worker still at 75% CPU (`a3-nvdec-30cams`) |
| a4 | frames stay on the GPU: `--arch cuda` (NVDEC planes to torch via DLPack, resize on the GPU, PyTorch YOLO11n); CUDA context flags fixed so FFmpeg and torch share it (a2b91cf) | 8 | 62.2 ms / 37.5 | 3.7% | 0 fps | per-frame NV12→RGB in 30 camera threads under the GIL: `nv12_to_rgb` 43.6% of GIL samples, a host→device copy and sync per frame; GPU busy 8.6% (`a4-gpu-resident-30cams`) |
| a5 | TensorRT engine (batch 1-32, 384x640, FP16) through Ultralytics: `--weights yolo11n.engine` | 8 | 36.7 ms / 38.0 | 5.2% | 0 fps | unchanged: inference was not the limit |
| a6 | copy the colour matrix to the GPU once (330a513) | 8 | 35.9 ms / 35.8 | 20.7% | 0 fps | `nv12_to_rgb` still 41.5% of GIL samples, launched once per frame (`a6-matrix-cached-30cams`) |
| a7 | convert per batch in the worker, on the detector's own CUDA stream (ba4274e) | 16 | 25.7 ms / 29.7 | 100% | 633.5 fps, 136 ms, 41.0, 67.2, 1.9 cores | worker at 78.7% CPU; Ultralytics NMS and box scaling, with 273 MB/s of predictions copied to the host (`a7-batched-convert-30cams`) |
| a8 | call the TensorRT engine directly and run one batched NMS on the GPU (ee8e06e) | **30** | 21.7 ms / 30.2 | 100% | **749.8 fps (100%), 27.4 ms, 36.0, 67.5, 1.5 cores** | worker at 49% CPU; GPU busy 30.7% (`a8-direct-trt-30cams`) |

The full numbers per stage are in `results/A/<stage>/sweep.csv`. The commands, from the repo root with the venv on `PATH`:

```bash
scripts/bench_stage.sh a0-naive 4,8 --arch naive --detector yolo --weights yolo11n.pt --size 1920x1080
scripts/bench_stage.sh a2-gil 4,8,16,30 --arch threads --detector yolo --weights yolo11n.pt --size 1920x1080 --batch 16 --workers 1
scripts/bench_stage.sh a3-nvdec 4,8,16,30 --arch threads --hwaccel cuda --detector yolo --weights yolo11n.pt --size 1920x1080 --batch 16 --workers 1
scripts/bench_stage.sh a8-direct-trt 4,8,16,30 --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.engine
scripts/profile_stage.sh a8-direct-trt-30cams 30 --arch cuda --size 640x384 --batch 16 --workers 1 --detector trt --weights yolo11n.engine
```

a1 uses the a2 command on the code before 522f6a1. a4 to a7 use the a8 command on the code at their commit, with `--weights yolo11n.pt` for a4. Each stage's exact command is in `results/A/<stage>/command.txt`. The engine is built by `scripts/export_trt.py --weights yolo11n.pt --batch 32 --imgsz 384 640` (FP16, dynamic batch 1-32).

**After: 30 1080p streams, every frame**:

| streams | processed | p99 latency | GPU % (dmon) | NVDEC % | CPU |
|---:|---:|---:|---:|---:|---:|
| 8 | 200.0 of 200 fps | 21.7 ms | 30.2 | 21.1 | 0.54 cores |
| 16 | 400.0 of 400 fps | 27.3 ms | 30.8 | 42.9 | 0.84 cores |
| 30 | 749.8 of 750 fps | 27.4 ms | 36.0 | 67.5 | 1.53 cores |

Compared with the naive pipeline at 8 streams: p99 latency went from 23.1 s to 21.7 ms, and CPU from 2.5 cores to 0.54. At 30 streams the 200 ms timeline shows one TensorRT execution per batch of 16, dense kernel blocks, and camera threads asleep in `poll` between frames:

![Nsight Systems, optimised pipeline at 30 streams: 200 ms](img/nsys-optimised-30cams.png)

What this says:

- **Two layers of bottleneck, and the profile found both.** The posting's symptom (behind at eight streams, GPU idle) was per-frame inference launch overhead. Batching fixed eight streams, and the next wall was the GIL, not the GPU. Every step from there on was about getting Python out of the per-frame path. `nvidia-smi` never read above 45.5% at any stage, because the GPU was never the limit.
- **Moving frames to the GPU first made things worse** (a3→a4: 16 streams fell from 99.9% to 3.7%). The per-frame conversion moved from FFmpeg's C code into 30 Python threads launching small kernels under one GIL. It paid off only once conversion was batched (a7). The order of fixes matters, and only re-measuring after each one shows it.
- **Two of the fixes were bugs in this codebase, found by the profiler.** PyAV's `timeout=` callback takes the GIL on every FFmpeg I/O callback: with it on, 16 streams processed 0.7%; with it off, 100% at p99 74 ms (`results/A/ab-nogil-timeout`). The replacement, FFmpeg's own RTSP socket timeout, raises only on its second expiry (10.2 s at a 5 s setting, measured), so it is set to half the read timeout and a test covers a frozen link. Also, NVDEC fails with `ENOTSUP` if torch creates the CUDA context first: FFmpeg needs the primary context with blocking sync, so the flags are set before the detector warms up, also with a test.
- **The direct TensorRT path gives the same boxes as Ultralytics.** `scripts/compare_trt_paths.py` on real frames matched 2781/2781 boxes (MOT17-04), 1483/1483 (MOT17-09) and 1357/1357 (MOT17-02) at IoU > 0.9, the worst IoU 0.976. It uses Ultralytics' predict NMS threshold (0.5); the first version used 0.7 and found extra boxes.
- **What limits it now:** at 30 main streams NVDEC is at 67.5%, the GPU is 30.7% busy, and the worker thread uses 49% of a core. More than 30 streams was not measured in this ladder. Detecting on 640x360 substreams instead of 1080p main streams (section 2) is the next lever, and was not part of this ladder.

Caveats: the a5 profile run was cut short when its tmux session was restarted, so a5 has sweep numbers but no profile; a6 profiles the same structure. "GPU busy" is the union of kernel and copy time over the span from the first to the last GPU activity in the 20 s capture (`scripts/analyze_profile.py`). In a1's 16-stream capture that span was only 4.5 s, because the run had collapsed and the GPU went quiet; its py-spy and pidstat data cover the full 15 s. `a1-batch16-16cams` and `a1-batch8` are the earlier profiles, taken before the warm-up fix.

## Next

1. GPU box: run the DeepStream stack ([deepstream.md](deepstream.md)) with `--policy all` and `--policy activity` on the rendered footage and on cameras through the relay; record detector batch occupancy, GPU and NVDEC utilisation; then the 72-hour soak with `--external-metrics`.
2. Real recordings: re-encode WILDTRACK as VBR substreams, re-run section 6, and score real detections with the same tracker and fusion against its annotations.
3. Queue wait by Little's law instead of per-person dwell.
4. Nightly recount on real recordings to give the audit bands real data.
