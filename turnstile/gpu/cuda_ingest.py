"""GPU-resident ingest for NVIDIA boxes: NVDEC decode -> CUDA tensor -> resize -> batched detector.

Frames never visit host memory:

    RTSP packets (CPU, tiny) -> NVDEC (PyAV hwaccel=cuda, is_hw_owned) -> NV12 planes via DLPack
    -> torch CUDA tensors -> NV12->RGB + resize on GPU -> one bounded GPU queue -> batch -> TensorRT

The CPU baseline spends most of its time in colour conversion and resize (see
README findings); here that work moves to the GPU, and the decode itself moves to
NVDEC, which is separate silicon from the CUDA cores the detector uses.

Status: written against PyAV 14+ and PyTorch 2.x, not yet run. Verify each layer with
`scripts/check_gpu.py` on the 4070 before benchmarking.
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path

import torch
import torch.nn.functional as F

from ..pipeline.detect import result_boxes
from ..pipeline.ingest import CameraReader, ReaderOptions, open_options
from ..pipeline.ledger import Ledger

log = logging.getLogger("turnstile.gpu")

# BT.709 limited-range YUV -> RGB (HD cameras); BT.601 differs slightly in the chroma terms
_YUV2RGB_709 = torch.tensor([[1.1644, 0.0, 1.7927], [1.1644, -0.2132, -0.5329], [1.1644, 2.1124, 0.0]])


_matrix_on: dict[torch.device, torch.Tensor] = {}


def _yuv2rgb_on(device: torch.device) -> torch.Tensor:
    """The colour matrix, copied to each device once.

    `.to(device)` per frame is a pageable host-to-device copy, which blocks the calling thread until
    the stream drains: profiled at 30 streams, one such sync per frame behind the detector's queued
    work made each reader's colour conversion take 33-60 ms.
    """
    m = _matrix_on.get(device)
    if m is None:
        m = _matrix_on[device] = _YUV2RGB_709.to(device)
    return m


def nv12_to_rgb_batch(y: torch.Tensor, uv: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """y: (B, H, W) uint8, uv: (B, H/2, W) interleaved or (B, H/2, W/2, 2) -> (B, 3, h, w) float in [0, 1].

    One set of kernels for the whole batch: a dozen launches per batch instead of per frame.
    """
    h, w = out_hw
    b = y.shape[0]
    yf = y.float().unsqueeze(1)  # B,1,H,W
    uvf = uv.reshape(b, uv.shape[1], -1, 2).permute(0, 3, 1, 2).float()  # B,2,H/2,W/2
    # resize luma and chroma straight to the detector size: never build a full-res RGB frame
    yr = F.interpolate(yf, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    uvr = F.interpolate(uvf, size=(h, w), mode="bilinear", align_corners=False)
    yuv = torch.stack([yr - 16.0, uvr[:, 0] - 128.0, uvr[:, 1] - 128.0], dim=1)  # B,3,h,w
    m = _yuv2rgb_on(yuv.device)
    rgb = torch.einsum("ij,bjhw->bihw", m, yuv) / 255.0
    return rgb.clamp_(0.0, 1.0)


def nv12_to_rgb(y: torch.Tensor, uv: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """y: (H, W) uint8, uv: (H/2, W) uint8 interleaved -> (3, h, w) float in [0, 1], on y.device."""
    return nv12_to_rgb_batch(y.unsqueeze(0), uv.unsqueeze(0), out_hw)[0]


def batch_from_frames(frames: list, out_hw: tuple[int, int]) -> torch.Tensor:
    """Frames as (y, uv) NV12 planes, or already (3, h, w) RGB -> one (B, 3, h, w) batch, order kept.

    Planes are grouped by resolution, so cameras of different sizes still convert in a few launches.
    """
    if not isinstance(frames[0], tuple):
        return torch.stack(frames)
    out: list[torch.Tensor | None] = [None] * len(frames)
    groups: dict[tuple, list[int]] = {}
    for i, (y, uv) in enumerate(frames):
        groups.setdefault((tuple(y.shape), tuple(uv.shape)), []).append(i)
    for idx in groups.values():
        rgb = nv12_to_rgb_batch(
            torch.stack([frames[i][0] for i in idx]), torch.stack([frames[i][1] for i in idx]), out_hw
        )
        for k, i in enumerate(idx):
            out[i] = rgb[k]
    return torch.stack(out)  # type: ignore[arg-type,unused-ignore]


def plane_to_tensor(plane) -> torch.Tensor:
    """A PyAV CUDA frame plane -> torch CUDA tensor, zero-copy.

    `torch.from_dlpack(plane)` would call `plane.__dlpack__(stream=<torch's current stream>)`,
    which PyAV refuses: it only exports CUDA planes with stream=None and leaves ordering to the
    caller. So take the capsule ourselves. Ordering holds without a device-wide sync because
    with `is_hw_owned` PyAV opens the device's primary context (the one PyTorch uses) and
    FFmpeg queues NVDEC's surface copy on that context's default stream; use the result on
    PyTorch's default stream (see `on_decode_stream`) and it runs after the copy.
    """
    return torch.from_dlpack(plane.__dlpack__())


CU_CTX_SCHED_BLOCKING_SYNC = 0x04  # the flags FFmpeg's CUDA device asks of the primary context


def share_primary_context(device: int = 0) -> None:
    """Make the GPU's primary context acceptable to FFmpeg's NVDEC; call before any CUDA work.

    With `is_hw_owned` FFmpeg decodes on the primary context (so frames are PyTorch's without a
    copy) and insists on CU_CTX_SCHED_BLOCKING_SYNC. If PyTorch creates that context first it does
    so with other flags, and every camera open then fails with ENOTSUP ("Primary context already
    active with incompatible flags"). Setting the flags up front lets the detector warm up first.
    """
    import ctypes

    cu = ctypes.CDLL("libcuda.so.1")

    def check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{what} failed with CUDA error {rc}")

    check(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check(cu.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
    flags, active = ctypes.c_uint(), ctypes.c_int()
    check(cu.cuDevicePrimaryCtxGetState(dev, ctypes.byref(flags), ctypes.byref(active)), "cuDevicePrimaryCtxGetState")
    if flags.value == CU_CTX_SCHED_BLOCKING_SYNC:
        return
    if active.value:
        raise RuntimeError(
            f"the CUDA primary context is already active with flags {flags.value:#x}; "
            "call share_primary_context() before PyTorch or anything else touches the GPU"
        )
    set_flags = getattr(cu, "cuDevicePrimaryCtxSetFlags_v2", None) or cu.cuDevicePrimaryCtxSetFlags
    check(set_flags(dev, CU_CTX_SCHED_BLOCKING_SYNC), "cuDevicePrimaryCtxSetFlags")


def on_decode_stream():
    """Context manager: run GPU work on the default stream, where FFmpeg wrote the frame."""
    return torch.cuda.stream(torch.cuda.default_stream())


class CudaReader(CameraReader):
    """CameraReader whose frames stay on the GPU. The sink receives the NV12 planes as CUDA tensors.

    The reader only copies the planes off the decoder's surface (two small device copies) and moves on:
    colour conversion and resize happen once per batch in the worker. Converting per frame here meant
    thirty threads each running a dozen PyTorch ops per frame under the GIL, with a host sync behind
    the detector's queued work on every one (profiled: 33-60 ms per frame at 16-30 streams).
    """

    def _open(self):
        import av
        from av.codec.hwaccel import HWAccel

        return av.open(
            self.url,
            options=open_options(self.opts),  # no PyAV timeout: see open_options
            hwaccel=HWAccel(device_type="cuda", allow_software_fallback=False, is_hw_owned=True),
        )

    def _convert(self, frame) -> tuple[torch.Tensor, torch.Tensor]:
        with on_decode_stream():
            # copies, so the decoder gets its surface back as soon as this frame is dropped
            return plane_to_tensor(frame.planes[0]).clone(), plane_to_tensor(frame.planes[1]).clone()


class GpuQueue:
    """Bounded queue of frames on the GPU (NV12 planes); the worker converts each batch (no host copies)."""

    def __init__(self, ledger: Ledger, maxsize: int = 256):
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.ledger = ledger

    def __call__(self, cam, pts_s, t_decoded, t_captured, image) -> None:
        try:
            self.q.put_nowait((None, cam, t_captured, image))
        except queue.Full:
            self.ledger.mark(cam, "dropped_queue")

    def get(self, timeout: float):
        return self.q.get(timeout=timeout)

    def release(self, slot) -> None:
        pass

    def qsize(self) -> int:
        return self.q.qsize()


class TrtEngine:
    """A YOLO detect engine run directly: `execute_async_v3` on the caller's current CUDA stream.

    Ultralytics runs a dynamic-shape engine with the synchronous `execute_v2`, outside any stream we
    choose, then builds a Results object and runs NMS per image in Python. At 30 streams that per-image
    work was the worker thread's main cost (profiled: NMS 21% of its samples).
    """

    def __init__(self, path: str):
        import tensorrt as trt

        data = Path(path).read_bytes()
        # Ultralytics prefixes the engine with its metadata: a 4-byte little-endian length, then JSON
        n = int.from_bytes(data[:4], "little")
        if 0 < n < len(data) and data[4:5] == b"{":
            data = data[4 + n :]
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(f"could not load the TensorRT engine {path}")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        ins = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outs = [n for n in names if n not in ins]
        if len(ins) != 1 or len(outs) != 1:
            raise ValueError(f"expected one input and one output, got {ins} -> {outs}")
        self.inp, self.out = ins[0], outs[0]
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.in_dtype = dtypes[self.engine.get_tensor_dtype(self.inp)]
        self.out_dtype = dtypes[self.engine.get_tensor_dtype(self.out)]

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        """(B, 3, h, w) in [0, 1] on the GPU -> raw detect output (B, 4 + classes, anchors)."""
        batch = batch.to(self.in_dtype).contiguous()
        if not self.context.set_input_shape(self.inp, tuple(batch.shape)):
            raise ValueError(f"batch {tuple(batch.shape)} is outside the engine's optimisation profile")
        out = torch.empty(tuple(self.context.get_tensor_shape(self.out)), dtype=self.out_dtype, device=batch.device)
        self.context.set_tensor_address(self.inp, batch.data_ptr())
        self.context.set_tensor_address(self.out, out.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        return out


def person_boxes(pred: torch.Tensor, conf: float = 0.25, iou: float = 0.5) -> list[torch.Tensor]:
    """YOLO detect output (B, 4 + classes, anchors) -> per image an (n, 4) xyxy tensor of people.

    Ultralytics' rule for classes=[0]: a box is kept when its best class is person and that score
    passes `conf`, then NMS at `iou` (0.5 is Ultralytics' predict default since 8.4, PREDICT_IOU).
    Here it is one batched NMS for the whole batch, and the only host sync is the per-image count.
    """
    import torchvision

    pred = pred.float()
    scores = pred[:, 4:, :]
    person = scores[:, 0, :]
    keep = (scores.argmax(1) == 0) & (person > conf)
    b, a = keep.nonzero(as_tuple=True)
    xywh = pred[b, :4, a]  # (K, 4)
    xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dim=1)
    k = torchvision.ops.batched_nms(xyxy, person[b, a], b, iou)
    b, xyxy = b[k], xyxy[k]
    counts = torch.bincount(b, minlength=pred.shape[0]).tolist()
    return list(torch.split(xyxy[torch.argsort(b, stable=True)], counts))


class TrtDetector:
    """TensorRT engine through Ultralytics; takes a list of frames on the GPU: (y, uv) NV12 planes or RGB tensors.

    Everything runs on the detector's own CUDA stream. The readers' plane copies are on the legacy
    default stream, and FFmpeg syncs that stream on every decoded frame; with conversion and inference
    there too, each camera's decode waited for whole inference batches.

    Build the engine on the target GPU (engines are not portable between GPUs):
        python scripts/export_trt.py --weights yolo11n.pt --batch 32 --imgsz 384 640
    """

    def __init__(self, engine: str, imgsz: tuple[int, int] = (384, 640)):
        # an .engine runs directly (TrtEngine); .pt weights go through Ultralytics, for comparison
        self.trt = TrtEngine(engine) if engine.endswith(".engine") else None
        if self.trt is None:
            from ultralytics import YOLO

            self.model = YOLO(engine, task="detect")
        self.imgsz = imgsz
        self.lock = threading.Lock()
        self.stream = torch.cuda.Stream()  # non-blocking: never waits on the default stream's decode work

    def __call__(self, images):
        with self.lock, torch.cuda.stream(self.stream):
            self.stream.wait_stream(torch.cuda.default_stream())  # the readers' plane copies (GPU-side wait)
            for f in images:  # tell the allocator these planes are still read on this stream
                for t in f if isinstance(f, tuple) else (f,):
                    t.record_stream(self.stream)
            batch = batch_from_frames(images, self.imgsz)  # B,3,h,w on GPU, in [0, 1]
            if self.trt is not None:
                return person_boxes(self.trt(batch))
            # no half=: the engine's precision is fixed at build time (FP16 via ModelOpt), its input stays FP32
            results = self.model.predict(batch, classes=[0], imgsz=self.imgsz, verbose=False)
            return result_boxes(results)


def start_cuda_readers(
    urls: dict[str, str], sink, ledger: Ledger, stop: threading.Event, opts: ReaderOptions
) -> list[CudaReader]:
    readers = [CudaReader(cam, url, sink, ledger, stop, opts) for cam, url in urls.items()]
    for r in readers:
        r.start()
    return readers
