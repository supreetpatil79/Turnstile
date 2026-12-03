# 0005: DeepStream in production, Python bench for measurement

- Status: accepted; DeepStream layer not yet run on hardware
- Date: 2026-12-03

## Context

The bench pipeline is Python with per-frame work, good for measuring designs but not for running 30 cameras on one GPU: frames are copied to host memory and every frame crosses the interpreter.

## Decision

Production runs on DeepStream (nvurisrcbin, NVDEC, nvstreammux, nvinfer with a TensorRT YOLO engine, nvtracker, nvdsanalytics). Python is limited to pad probes that call the same scheduler and fusion code the bench uses. The bench drives the DeepStream app through the same fault relay and scores it through its `/metrics`, which uses the bench's metric names.

## Alternatives considered

- **Custom GStreamer pipeline.** More control, more code to own; DeepStream already solves batching and zero-copy.
- **Triton Inference Server behind the bench pipeline.** Good batching, but decode and copies stay on the CPU side.
- **Keep the Python pipeline with NVDEC via PyAV.** Implemented as the `cuda` bench path for comparison; useful, not the production target.

## Consequences

- Production depends on NVIDIA's container images and pyds versions; pinned in `deepstream/Dockerfile`.
- Logic shared with the bench is unit-tested without a GPU; the GStreamer glue is not, until it runs on the target box.
