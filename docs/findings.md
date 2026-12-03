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

## Next

1. GPU box: run the DeepStream stack ([deepstream.md](deepstream.md)) with `--policy all` and `--policy activity` on the rendered footage and on cameras through the relay; record detector batch occupancy, GPU and NVDEC utilisation; then the 72-hour soak with `--external-metrics`.
2. Real recordings: re-encode WILDTRACK as VBR substreams, re-run section 6, and score real detections with the same tracker and fusion against its annotations.
3. Queue wait by Little's law instead of per-person dwell.
4. Nightly recount on real recordings to give the audit bands real data.
