"""NVDEC on PyTorch's context works whichever touches the GPU first (needs an NVIDIA GPU; skipped elsewhere)."""

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

SCRIPT = """
import sys
import av, torch
from av.codec.hwaccel import HWAccel
from turnstile.gpu.cuda_ingest import share_primary_context
if sys.argv[2] == "shared":
    share_primary_context()
torch.zeros(1, device="cuda")  # the detector warms up first, as Pipeline does
c = av.open(sys.argv[1], hwaccel=HWAccel(device_type="cuda", allow_software_fallback=False, is_hw_owned=True))
print(next(c.decode(video=0)).format.name)
"""


def _decode_after_torch(clip: Path, mode: str) -> subprocess.CompletedProcess:
    # a fresh process: the primary context must not exist yet
    return subprocess.run([sys.executable, "-c", SCRIPT, str(clip), mode], capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from turnstile.sim import clips

    return clips.synthetic(tmp_path_factory.mktemp("clip") / "c.mp4", seconds=1, size="320x180", bitrate="256k")


def test_nvdec_fails_when_pytorch_creates_the_context_first(clip: Path) -> None:
    r = _decode_after_torch(clip, "plain")
    assert r.returncode != 0
    assert "Operation not supported" in r.stderr  # FFmpeg: "Primary context already active with incompatible flags"


def test_share_primary_context_lets_the_detector_go_first(clip: Path) -> None:
    r = _decode_after_torch(clip, "shared")
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "cuda"
