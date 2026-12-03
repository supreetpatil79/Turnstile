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

With a weaker ReID model (embedding noise doubled, `--reid-noise 0.35`), the ReID estimator's footfall error rises to +19.0% and identities per visitor to 1.67: weak appearance cannot re-link people across blind spots, so they are split, and each split near a door can count again. ReID quality is a footfall-accuracy input that can be measured here before picking a model.

Without cross-camera identity, a building with overlapping cameras reports 70% more visitors than it had. Scoring against truth found four bugs that a demo video would not have shown:

1. **Queue camera looking down the line**: people hid behind each other and queue length was off by 5 people. Mounted side-on, error fell to 0.6.
2. **Door line jitter**: a 0.4 m hysteresis band let position noise from distant cameras count one person twice; 1.0 m fixed it.
3. **Simultaneous births**: two cameras picking someone up in the same tick each minted an identity. New tracks are now clustered across cameras before identities are created.
4. **One-to-one assignment across cameras**: Hungarian matching made new tracks from different cameras compete for the same identity; the loser became a duplicate (north door 62 counted vs 51 true). Assignment is now one-to-one within a camera and many-to-one across cameras (55 vs 51). Footfall error over 10 minutes of normal traffic went from +22% to +3%.

What is still weak, and said plainly:

- **Footfall error grows with crowding**: +6% in the first 15-minute window, +18% during the rush. Identity swaps at doorways under density.
- **Queue wait time fails when the queue saturates.** True waits reach ~6 minutes; identities fragment in a long, still line, so measured waits are split and the median error is ~150 s. Queue *length* stays within ~1.5 people, so the fix is to stop following individuals: estimate wait with Little's law (wait = mean queue length / service rate, with service rate counted at the counter line).
- **ReID did not improve footfall here** (+11.6% vs +8.3%): door counting depends on short-range continuity, which position already gives. ReID earns its place on unique visitors and dwell across the building (purer identities, better occupancy), not on door counts.
- The detector and the ReID embeddings are simulated. Their failure modes are modelled, not measured; the next step is real detections on real multi-camera footage.

## 5. Network and bill

`turnstile budget --cams 30 --main-mbps 2` reproduces the posting's figure: 60 Mbit/s, **648 GB/day**, 19.4 TB for 30 days of retention. Shipping main streams to the cloud would use 60-120% of a 100 Mbit/s uplink: not an option. Shipping substreams (15 Mbit/s) is possible but puts analytics at the mercy of the link. Analysing on site and sending only the 15-minute reports and alert clips uses ~13 MB/day.

> **Live:** decode substreams, detect, track, place on the floor plan, merge across cameras, alerts.
> **Waits:** ReID re-linking across blind spots, a nightly recount of recorded footage to audit the live numbers, sampling frames for model improvement.
> **Never leaves the building:** video, frames, appearance embeddings. Counts, queues and alert metadata go up.

![Dashboard during a soak: fault windows shaded, per-camera loss](dashboard.jpg)

## Next

1. GPU box: `scripts/check_gpu.py`, then `scripts/bench_gpu.sh` (NVDEC ceiling, TensorRT batch sizes, 8-64 cameras end to end), then the 72-hour soak.
2. Real detections on real multi-camera footage (WILDTRACK, AI City) through the same tracker and fusion, scored against their annotations.
3. Queue wait by Little's law instead of per-person dwell.
4. Nightly recount: re-run the day's recordings offline and publish the gap between live and audited counts.
