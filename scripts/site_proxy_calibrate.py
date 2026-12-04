"""Add a proxy empty-scene calibration to a relay site file, for --policy activity on footage with no empty scene.

    python scripts/site_proxy_calibrate.py --site site/site.yaml --out site-cal/site.yaml \
        --clip media/real/MOT17-04_sub.mp4 --clip media/real/MOT17-02_sub.mp4 ...

Camera N (cam01 = 0) plays clip N mod len(clips), as `turnstile building` assigns them, so give the clips in
the building's order. Each camera's empty_bytes is the 5th percentile of its clip's P-frame sizes, the same
proxy as scripts/mot17_prepare.py: real footage of a busy scene has no empty level to learn, so this sits
above a true empty level and lets the scheduler go idle more readily than a real calibration would.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mot17_prepare import packets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", action="append", required=True, help="substream clips, in the building's order")
    args = ap.parse_args()
    empty = []
    for clip in args.clip:
        sizes, keys = packets(Path(clip))
        p = [s for s, k in zip(sizes, keys, strict=True) if not k]
        empty.append(round(float(np.percentile(p, 5)), 1))
        print(f"{clip}: P-frame bytes p5 {empty[-1]:.0f} / median {np.median(p):.0f}")
    site = yaml.safe_load(Path(args.site).read_text())
    for i, cam in enumerate(site["cameras"]):
        cam["empty_bytes"] = empty[i % len(empty)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(site, sort_keys=False))
    print(out)


if __name__ == "__main__":
    main()
