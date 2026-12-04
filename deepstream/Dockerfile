# FloorSense pipeline on DeepStream 7.1 (Ubuntu 22.04, CUDA 12.6, Python 3.10).
# Build from the repo root:  docker build -f deepstream/Dockerfile -t floorsense-ds .
FROM nvcr.io/nvidia/deepstream:7.1-triton-multiarch

ARG PYDS_WHL=https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.2.0/pyds-1.2.0-cp310-cp310-linux_x86_64.whl
ARG CUDA_VER=12.6

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-pip python3-gi python3-gst-1.0 git curl \
 && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir "${PYDS_WHL}"

# YOLO output parser and engine builder for nvinfer
RUN git clone --depth 1 https://github.com/marcoslucianops/DeepStream-Yolo /opt/DeepStream-Yolo \
 && CUDA_VER=${CUDA_VER} make -C /opt/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo

WORKDIR /app
COPY pyproject.toml ./
COPY turnstile ./turnstile
RUN pip3 install --no-cache-dir ".[deepstream]"
COPY deepstream ./deepstream
# nvinfer (via DeepStream-Yolo) writes the built engine to the working directory: keep it on the models volume
WORKDIR /models

# GIO asks libproxy for a proxy on every RTSP connect; with 30 cameras connecting at once libproxy throws
# ("Unable to read configuration") and aborts the process. Cameras are on the site LAN: no proxy lookup.
ENV GIO_USE_PROXY_RESOLVER=dummy

EXPOSE 9108
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s CMD curl -fs localhost:9108/metrics >/dev/null || exit 1
ENTRYPOINT ["python3", "/app/deepstream/app/floorsense_ds.py"]
CMD ["--site", "/site/site.yaml", "--reports", "/data/reports.jsonl", "--mqtt", "mqtt:1883"]
