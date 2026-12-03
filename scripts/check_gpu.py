"""Run on the NVIDIA box before benchmarking. Checks each GPU layer separately and says which one fails.

python scripts/check_gpu.py --clip media/synthetic_1080p25.mp4 [--engine yolo11n.engine]
"""

import argparse
import sys
import time


def step(name, fn):
    t = time.perf_counter()
    try:
        out = fn()
        print(f"[ok]   {name} ({(time.perf_counter() - t) * 1000:.0f} ms){': ' + str(out) if out is not None else ''}")
        return out
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="media/synthetic_1080p25.mp4")
    ap.add_argument("--engine")
    a = ap.parse_args()

    import av
    from av.codec.hwaccel import HWAccel, hwdevices_available

    def has_cuda_device() -> str:
        available = hwdevices_available()
        if "cuda" not in available:
            raise RuntimeError(
                f"available: {available}; this PyAV build lacks NVDEC, build av against an FFmpeg with --enable-nvdec"
            )
        return "cuda"

    step("PyAV FFmpeg has a CUDA hw device", has_cuda_device)
    import torch

    def gpu_name() -> str:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        return torch.cuda.get_device_name(0)

    step("PyTorch sees the GPU", gpu_name)

    def decode_on_gpu():
        c = av.open(a.clip, hwaccel=HWAccel(device_type="cuda", allow_software_fallback=False, is_hw_owned=True))
        n, t = 0, time.perf_counter()
        for f in c.decode(video=0):
            n += 1
            if n == 1:
                first = f
            if n >= 250:
                break
        return first, n / (time.perf_counter() - t)

    frame, fps = step("NVDEC decodes the clip, frames stay on the GPU", decode_on_gpu)
    print(f"       single-stream NVDEC decode: {fps:.0f} fps, frame format {frame.format.name}")

    y = step("DLPack: luma plane -> torch CUDA tensor", lambda: torch.from_dlpack(frame.planes[0]))
    print(f"       {tuple(y.shape)} {y.dtype} on {y.device}")
    uv = torch.from_dlpack(frame.planes[1])

    from turnstile.gpu.cuda_ingest import nv12_to_rgb

    rgb = step("NV12 -> RGB + resize on GPU", lambda: nv12_to_rgb(y, uv, (384, 640)))
    print(f"       {tuple(rgb.shape)}, mean {rgb.mean().item():.3f} (should be roughly 0.3-0.6 for the test pattern)")

    if a.engine:
        from turnstile.gpu.cuda_ingest import TrtDetector

        det = step("TensorRT engine loads", lambda: TrtDetector(a.engine))
        for bs in (1, 8, 16, 32):
            batch = [rgb] * bs
            det(batch)  # warm up
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(20):
                det(batch)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) / 20 * 1000
            print(f"       batch {bs:>2}: {ms:6.2f} ms/batch, {bs / ms * 1000:7.0f} images/s")


if __name__ == "__main__":
    main()
