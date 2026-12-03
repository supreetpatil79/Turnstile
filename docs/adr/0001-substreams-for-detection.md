# 0001: Detect on substreams, record main streams

- Status: accepted
- Date: 2026-12-03

## Context

30 cameras at 1080p25 is 750 frames/s to decode. On a 10-core CPU the bench sustained ~750-790 frames/s (about 31 cameras) and then collapsed: at 48 cameras only 14% of frames were processed, because frames aged past the staleness limit after their decode work had been spent. Colour conversion and resize to the detector size cost more CPU than decoding itself. Footfall needs ~5 fps and people 40-200 px tall, not 1080p.

## Decision

The analytics pipeline pulls each camera's substream (640x360 or D1, VBR, fixed 1-2 s GOP). The recorder keeps the main stream for evidence and retention.

## Alternatives considered

- **Decode main streams on NVDEC and resize on the GPU.** Viable on a GPU box, but it spends NVDEC sessions and memory bandwidth on pixels the detector throws away, and it does nothing for CPU-only fallback.
- **Ask the recorder to transcode.** Most NVRs cannot, and those that can do it on a few channels.

## Consequences

- 96 substreams decoded at 99.7% on about three CPU cores in the bench; NVDEC headroom is left for inference-side work.
- Small or distant people are harder to detect at 360p; cameras covering large areas may need the main stream or a higher substream resolution. `probe-stream` reports the resolution per camera.
- Site setup must configure substreams (see `docs/cameras-and-nvrs.md`).
