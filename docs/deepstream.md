# Running the DeepStream pipeline

Needs Linux (Ubuntu 22.04/24.04), an NVIDIA GPU with driver >= 550, Docker and the NVIDIA Container Toolkit. Design: [architecture.md](architecture.md).

## 1. Model

```bash
deepstream/export_model.sh          # writes models/yolo11n.onnx and models/labels.txt
```

nvinfer builds the TensorRT engine from the ONNX on first start (a few minutes) and caches it in `models/`.

## 2. Footage and site file

Rendered footage with ground truth (people included), from any machine:

```bash
python -m turnstile schedule-eval --name busy           # results/schedule-busy/video/camNN.mp4
python -m turnstile site-export --from-render results/schedule-busy/video --path-prefix /media/world --out site/site.yaml
```

Or live cameras through the fault relay (`python -m turnstile building --cams 9` and `python -m turnstile relay ...` on the host):

```bash
python -m turnstile site-export --host <host-ip> --port 9554 --out site/site.yaml
```

For a real building, write `site/site.yaml` by hand: one entry per camera with its substream URL and image-to-floor homography (four floor points marked in the image are enough), the doors and the queue zone.

## 3. Run

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

- Grafana: `http://<box>:3000` (dashboard "FloorSense pipeline")
- Pipeline metrics: `http://<box>:9108/metrics`
- Reports: MQTT topic `floorsense/<site>/reports`, and `/data/reports.jsonl` in the pipeline volume

Compare the standard pipeline with compute-follows-people by restarting with `--policy all` and `--policy activity` and reading the "Detector frames/s per camera" and GPU panels.

## 4. Soak it

With the pipeline reading from the relay (`site-export --port 9554`), on the host:

```bash
python -m turnstile soak --cams 9 --hours 72 --stream sub --external-metrics http://localhost:9108/metrics
```

The soak report attributes every lost frame to a scheduled fault or calls it unexplained, and records memory, threads and file handles from the pipeline's own process metrics.

## Not yet verified

Written against DeepStream 7.1 and pyds 1.2.0 and unit-tested off-GPU (`deepstream/app/logic.py`); the GStreamer layer itself has not run yet. Things to check first on the box: that `nvurisrcbin` exposes its parser and decoder through `deep-element-added`, the pyds wheel URL for the installed DeepStream version, and the DCGM exporter tag.
