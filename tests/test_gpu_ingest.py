"""The GPU ingest's tensor logic, run on CPU tensors (no GPU or NVDEC needed)."""

import pytest

torch = pytest.importorskip("torch")

from turnstile.gpu.cuda_ingest import nv12_to_rgb, plane_to_tensor  # noqa: E402

H, W = 36, 64


def _nv12(y: int, u: int, v: int, pitch: int | None = None):
    """A flat-colour NV12 frame; with `pitch`, planes are views into wider rows like NVDEC surfaces."""
    p = pitch or W
    luma = torch.full((H, p), y, dtype=torch.uint8)[:, :W]
    chroma = torch.empty((H // 2, p), dtype=torch.uint8)
    chroma[:, 0::2], chroma[:, 1::2] = u, v
    return luma, chroma[:, :W]


@pytest.mark.parametrize(
    ("yuv", "rgb"),
    [
        ((16, 128, 128), (0.0, 0.0, 0.0)),  # BT.709 limited-range black
        ((235, 128, 128), (1.0, 1.0, 1.0)),  # white
        ((63, 102, 240), (1.0, 0.0, 0.0)),  # red
        ((173, 42, 26), (0.0, 1.0, 0.0)),  # green
        ((32, 240, 118), (0.0, 0.0, 1.0)),  # blue
    ],
)
def test_nv12_to_rgb_bt709_colours(yuv, rgb):
    y, uv = _nv12(*yuv)
    out = nv12_to_rgb(y, uv, (H // 2, W // 2))
    assert out.shape == (3, H // 2, W // 2)
    assert torch.allclose(out.mean(dim=(1, 2)), torch.tensor(rgb), atol=0.01)


def test_nv12_to_rgb_accepts_pitched_and_paired_chroma():
    """NVDEC planes come with a row pitch wider than the image, and PyAV exports chroma as (H/2, W/2, 2)."""
    y, uv = _nv12(63, 102, 240, pitch=128)
    assert not y.is_contiguous()
    flat = nv12_to_rgb(y, uv, (H, W))
    paired = nv12_to_rgb(y, uv.reshape(H // 2, W // 2, 2), (H, W))
    assert torch.equal(flat, paired)


def test_plane_to_tensor_exports_without_a_stream():
    """PyAV refuses __dlpack__(stream=...) for CUDA planes; torch.from_dlpack(plane) would pass one."""

    class Plane:
        def __init__(self):
            self.data = torch.arange(6, dtype=torch.uint8).reshape(2, 3)

        def __dlpack__(self, *, stream=None):
            if stream is not None:
                raise NotImplementedError("CUDA stream synchronization is not supported")
            return self.data.__dlpack__()

        def __dlpack_device__(self):
            return self.data.__dlpack_device__()

    plane = Plane()
    t = plane_to_tensor(plane)
    assert torch.equal(t, plane.data)
    t[0, 0] = 99  # zero-copy: same memory
    assert plane.data[0, 0] == 99


def test_batch_conversion_matches_per_frame_and_keeps_order():
    """Readers hand over NV12 planes; the worker converts a mixed-resolution batch in groups."""
    from turnstile.gpu.cuda_ingest import batch_from_frames

    small = [_nv12(16 + 40 * i, 128, 128) for i in range(3)]
    big_y = torch.full((2 * H, 2 * W), 200, dtype=torch.uint8)
    big_uv = torch.full((H, 2 * W), 128, dtype=torch.uint8)
    frames = [small[0], (big_y, big_uv), small[1], small[2]]
    out = batch_from_frames(frames, (H // 2, W // 2))
    assert out.shape == (4, 3, H // 2, W // 2)
    for k, (y, uv) in enumerate(frames):
        assert torch.allclose(out[k], nv12_to_rgb(y, uv, (H // 2, W // 2)), atol=1e-5)


def test_batch_from_rgb_tensors_just_stacks():
    from turnstile.gpu.cuda_ingest import batch_from_frames

    rgb = [torch.rand(3, 8, 8) for _ in range(2)]
    assert torch.equal(batch_from_frames(rgb, (8, 8)), torch.stack(rgb))
