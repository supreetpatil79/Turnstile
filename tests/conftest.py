from __future__ import annotations

import shutil

import numpy as np
import pytest

from turnstile.site import export_site
from turnstile.world.layout import Layout, mall_atrium


@pytest.fixture
def layout() -> Layout:
    return mall_atrium()


@pytest.fixture
def site(layout: Layout) -> dict:
    return export_site(layout, {c.name: f"rtsp://recorder/{c.name}_sub" for c in layout.cameras})


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Integration tests need real binaries; skip them cleanly where those are missing."""
    missing = [b for b in ("mediamtx", "ffmpeg") if shutil.which(b) is None]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"needs {', '.join(missing)} on PATH")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
