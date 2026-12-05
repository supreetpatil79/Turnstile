# Running the DeepStream pipeline

Needs Linux (Ubuntu 22.04/24.04), an NVIDIA GPU with driver >= 550, Docker and the NVIDIA Container Toolkit. Design: [architecture.md](architecture.md).

## 1. Model

```bash
deepstream/export_model.sh                               # writes models/yolo11n.onnx and models/labels.txt
PYTHON=.venv/bin/python deepstream/export_model.sh       # reuse an env that has ultralytics and onnx
```

nvinfer builds the TensorRT engine from the ONNX on first start and caches it as `models/model_b30_gpu0_fp16.engine` (138 s on the RTX 4070). The image runs from `/models` because DeepStream-Yolo's builder writes the engine to the working directory; from anywhere else it is rebuilt on every start, and a 2-minute start trips nvurisrcbin's RTSP watchdog. The engine is built for batch 30; rebuild (delete the file) to change that.

## 2. Footage and site file

Rendered footage with ground truth (people included), from any machine:

```bash
turnstile schedule-eval --name busy           # results/schedule-busy/video/camNN.mp4
turnstile site-export --from-render results/schedule-busy/video --path-prefix /media/world --out site/site.yaml
```

Or live cameras through the fault relay (`turnstile building --cams 9` and `turnstile relay ...` on the host):

```bash
turnstile site-export --host <host-ip> --port 9554 --out site/site.yaml
```

For a real building, write `site/site.yaml` by hand: one entry per camera with its substream URL and image-to-floor homography (four floor points marked in the image are enough), the doors and the queue zone.

## 3. Run

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

- Grafana: `http://<box>:3000` (dashboard "FloorSense pipeline")
- Pipeline metrics: `http://<box>:9108/metrics`
- Reports: MQTT topic `floorsense/<site>/reports`, and `/data/reports.jsonl` in the pipeline volume

Compare the standard pipeline with compute-follows-people by restarting with `--policy all` and `--policy activity` and reading the "Detector frames/s per camera" and GPU panels. `POLICY`, `STRIDE` (detector on every Nth frame of an active camera, default 5) and `REPORT_S` are read from the environment by compose.

Measured runs, from outside the container (ledger deltas after a warm-up, p99, `nvidia-smi dmon`, CPU from `/proc`, the VM clock ratio):

```bash
scripts/ds_run.sh NAME all 1 300 60          # restart with POLICY=all STRIDE=1, measure 300 s after 60 s
scripts/ds_profile.sh NAME 30                # pidstat -t and py-spy on the running pipeline
```

`--policy activity` needs each camera's empty-scene P-frame size (`empty_bytes` in the site file, learned while the building is closed). Without it the scheduler fails open and runs every camera like `--policy all`.

## 4. Soak it

With the pipeline reading from the relay (`site-export --port 9554`), on the host:

```bash
turnstile soak --cams 9 --hours 72 --stream sub --external-metrics http://localhost:9108/metrics
scripts/ds_soak.sh NAME 72 30 all 1      # the same with 30 real-footage cameras, the pipeline restarted onto
                                         # the soak's relay and a clock check either side: results/soak/NAME/
```

The soak report attributes every lost frame to a scheduled fault or calls it unexplained, and records memory, threads and file handles from the pipeline's own process metrics. A fault is charged with loss up to 25 s after it ends: 15 s for the reconnect and catch-up, 10 s because the ledger counts a missing frame as lost only once it is 10 s late. The first minute has no faults; loss while the pipeline connects to its cameras is reported as start-up loss. A pipeline restart is counted on its own and never explained away. `MEAN_GAP=20` before `ds_soak.sh` fires a fault every 20 s on average instead of every 120 s.

The ledger itself is checked by `scripts/ds_ledger_probe.sh NAME`: 9 relay cameras (`CAMS=30` for the soak's 30), one throttled, one stalled, one delayed, the rest untouched, with `--packet-log` tracing every buffer at the counting parser and at NVDEC. `scripts/ledger_check.py` then compares the exported ledger with the trace and with the untouched cam01, and replays the trace through the current ledger code.

## 5. Score it against ground truth

File sources normally loop like cameras. `--play-once` plays each file once and exits at the end, with a final report for the partial window; `--realtime` paces files at their frame rate instead of flat out. `--box-log` writes the tracker's boxes and ids per processed frame, `--det-log` the detector's own boxes before the tracker, both numbered from the PTS so they line up with the source's frame numbers.

MOT17 train (hand-labelled people, CC BY-NC-SA 3.0, kept out of the repository):

```bash
python scripts/mot17_prepare.py --mot ~/datasets/mot17det/train     # media/mot17/*.mp4, results/mot17/sites/
scripts/mot17_run.sh NAME all 1                                      # one container run per sequence
python scripts/mot_score.py --run results/mot17/NAME --mot ~/datasets/mot17det/train
```

`mot_score.py` uses TrackEval (MOT17 preprocessing: distractors, static people and reflections are not counted against the detector), and reports detection recall and precision, MOTA, IDF1 and HOTA, over all frames and over the frames the detector ran on.

## Verified

On an RTX 4070 (driver 621.40) under WSL2, DeepStream 7.1 (`nvcr.io/nvidia/deepstream:7.1-triton-multiarch`), pyds 1.2.0: 30 RTSP substreams through the fault relay, YOLO11n FP16 through DeepStream-Yolo, NvDCF, nvdsanalytics, Prometheus and Grafana, the DCGM exporter (which works under WSL2), and MQTT reports (`docker exec floorsense-mqtt-1 mosquitto_sub -h localhost -t 'floorsense/#' -v -C 1 -W 100` received one on `floorsense/synthetic-atrium/reports`). Fixed on the way, each with its commit:

- the engine was rebuilt on every start (working directory; 8509bba),
- the first RTSP reconnect segfaulted the process (`source-id` left at -1; 361ad17),
- 30 cameras connecting at once aborted the process inside libproxy (`GIO_USE_PROXY_RESOLVER=dummy` in the image; 9a50456),
- every RTSP frame was counted twice, with false losses, because nvurisrcbin has two `h264parse` elements for RTSP (bb266e6),
- one camera of 30 reconnected forever with a 2 s RTSP watchdog (now 10 s; 241cb3c),
- reconnects were invisible, and the outage after one was charged as lost frames (nvurisrcbin's bus warning is now counted; b6ef82d),
- `--policy activity` let a camera sleep while someone stood still in it (the tracker now holds it awake; 5e7dae5),
- `--realtime` did not pace file runs, because nvstreammux restamps its batches (paced per camera before the muxer; c4c0233),
- memory grew 330 MB an hour: the live fusion kept every identity's history and closed track (08f6094),
- one camera reconnecting cost every other camera frames, because nvurisrcbin drops what a stall leaves in the jitter buffer (`drop-on-latency` off; 9ba5776),
- on a congested link the ledger skipped frames without a timestamp and counted the gaps as lost (891d120),
- a wall-clock step (the host's time service, 9.4 s) read as latency; steps are now counted as `turnstile_clock_steps` and latency is not sampled for 5 s after one (038701a),
- a frame stamped early, with a number already seen, left its own hole to be counted as lost (cac328c).
- In the soak scripts: a leftover pipeline was sampled as the new run's first process (cfce7a4), and loss the ledger confirms late was called unexplained (0b334dc).
