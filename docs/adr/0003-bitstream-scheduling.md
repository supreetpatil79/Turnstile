# 0003: Compute follows people, driven by the compressed bitstream

- Status: accepted (simulation); to be validated on real recordings and on GPU
- Date: 2026-12-03

## Context

A standard pipeline decodes and infers every camera at the same rate, so cost scales with camera count. Most cameras show empty floor most of the time. In VBR streams, compressed frame size follows scene change, before any decoding.

## Decision

Per camera, a scheduler reads packet sizes and decides what reaches the detector: keyframes only while idle; 5 fps while the bitstream shows motion or the tracker holds someone in view. Waking mid-GOP decodes the held-back packets so detection starts on the current frame. Each camera's empty-scene level is calibrated while the building is closed; an uncalibrated camera runs at full rate.

## Alternatives considered

- **Fixed sampling (`interval` in nvinfer).** Simple; cost still scales with cameras.
- **Pixel-domain motion detection.** Needs every frame decoded, which is the cost being avoided.
- **Motion vectors from the decoder.** A better signal, but not exposed by NVDEC or PyAV without extra work; packet size is free.

## Consequences

- On rendered video with ground truth: detector load 94% / 65% / 26% of standard in busy / quiet / night traffic, same footfall accuracy, HOTA within 0.01-0.03.
- Depends on VBR substreams and calibration; CBR streams and vendor "smart codecs" weaken it (`probe-stream` detects both).
- Motion alone missed people standing still; the tracker hold fixed that and is part of the design, not an option.
