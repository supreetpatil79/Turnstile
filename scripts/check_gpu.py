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
        detail = f": {out}" if isinstance(out, str) else ""  # tensors and frames get their own summary line
        print(f"[ok]   {name} ({(time.perf_counter() - t) * 1000:.0f} ms){detail}")
        return out
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="media/synthetic_1080p25.mp4")
    ap.add_argument("--engine")
    ap.add_argument("--iters", type=int, default=200, help="timed detector calls per batch size")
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
    if frame.format.name != "cuda":
        print(f"[FAIL] decoded frames are {frame.format.name}, not cuda: they were copied to host memory")
        sys.exit(1)
    print(f"       single-stream NVDEC decode: {fps:.0f} fps, frame format {frame.format.name}")

    from turnstile.gpu.cuda_ingest import nv12_to_rgb, on_decode_stream, plane_to_tensor

    y = step("DLPack: luma plane -> torch CUDA tensor", lambda: plane_to_tensor(frame.planes[0]))
    uv = plane_to_tensor(frame.planes[1])
    print(f"       luma {tuple(y.shape)} strides {y.stride()}, on {y.device}")
    print(f"       chroma {tuple(uv.shape)} strides {uv.stride()}")

    def matches_cpu_decode(n: int = 50) -> str:
        """Same clip, NVDEC (read through DLPack) vs FFmpeg's CPU decoder: H.264 decoding is bit-exact,
        so any difference means the GPU path reads a surface before NVDEC finished writing it."""
        import numpy as np

        gpu = av.open(a.clip, hwaccel=HWAccel(device_type="cuda", allow_software_fallback=False, is_hw_owned=True))
        cpu = av.open(a.clip)
        worst, frames = 0, 0
        for fg, fc in zip(gpu.decode(video=0), cpu.decode(video=0), strict=False):
            with on_decode_stream():
                yg = plane_to_tensor(fg.planes[0]).cpu().numpy()
            yc = fc.to_ndarray(format="yuv420p")[: fc.height]
            if yg.shape != yc.shape:
                raise RuntimeError(f"luma shape {yg.shape} vs CPU {yc.shape}")
            worst = max(worst, int(np.abs(yg.astype(np.int16) - yc.astype(np.int16)).max()))
            frames += 1
            if frames >= n:
                break
        gpu.close()
        cpu.close()
        if worst:
            raise RuntimeError(f"max luma difference {worst} over {frames} frames")
        return f"{frames} frames identical to the CPU decode"

    step("NVDEC frames read through DLPack match the CPU decoder", matches_cpu_decode)

    with on_decode_stream():
        rgb = step("NV12 -> RGB + resize on GPU", lambda: nv12_to_rgb(y, uv, (384, 640)))
    print(f"       {tuple(rgb.shape)}, mean {rgb.mean().item():.3f} (should be roughly 0.3-0.6 for the test pattern)")

    if a.engine:
        from turnstile.gpu.cuda_ingest import TrtDetector

        det = step("TensorRT engine loads", lambda: TrtDetector(a.engine))
        # per call: stack + TensorRT + NMS + results, i.e. what a worker pays per batch
        for bs in (1, 8, 16, 32):
            batch = [rgb] * bs
            for _ in range(10):  # warm up
                det(batch)
            times = []
            for _ in range(a.iters):
                torch.cuda.synchronize()
                t = time.perf_counter()
                det(batch)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t) * 1000)
            times.sort()
            mean = sum(times) / len(times)
            p50, p99 = times[len(times) // 2], times[int(0.99 * (len(times) - 1))]
            print(
                f"       batch {bs:>2}: mean {mean:6.2f} ms, p50 {p50:6.2f} ms, p99 {p99:6.2f} ms per batch, "
                f"{bs / mean * 1000:7.0f} images/s ({a.iters} calls)"
            )


if __name__ == "__main__":
    main()
