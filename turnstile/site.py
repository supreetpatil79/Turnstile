"""Site description shared by the simulator and the DeepStream app.

A site is cameras (stream URL, image size, image->floor homography) plus floor geometry
(doors with an inward direction, a queue zone). `export_site` writes one from the synthetic
building; `analytics_config` turns it into DeepStream's nvdsanalytics config by projecting
each door's counting line and the queue zone into every camera that sees them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .world.layout import Layout


def _scaled_floor_to_image(cam, size: tuple[int, int]) -> np.ndarray:
    """Floor (X, Y, 1) -> pixel in a stream of `size` (the camera model is defined at full resolution)."""
    s = np.diag([size[0] / cam.width, size[1] / cam.height_px, 1.0])
    return s @ cam.H_floor


def export_site(
    layout: Layout,
    url_for: dict[str, str],
    size: tuple[int, int] = (640, 360),
    name: str = "synthetic-atrium",
    load_only: dict[str, str] | None = None,
) -> dict:
    """`load_only` adds cameras with no floor geometry ("image_to_floor": null): the pipeline decodes,
    detects and tracks them like any other, but they never reach floor fusion or the door counts. It is
    how a scale test runs more cameras than the synthetic building has."""
    cams = []
    for cam in layout.cameras:
        f2i = _scaled_floor_to_image(cam, size)
        cams.append(
            {
                "id": cam.name,
                "url": url_for[cam.name],
                "image_size": list(size),
                "image_to_floor": np.linalg.inv(f2i).round(9).tolist(),
                "position": [cam.x, cam.y],
            }
        )
    for cam_id, url in (load_only or {}).items():
        cams.append({"id": cam_id, "url": url, "image_size": list(size), "image_to_floor": None})
    return {
        "site": name,
        "fps": 25,
        "report_minutes": 15,
        "cameras": cams,
        "doors": [
            {
                "name": d.name,
                "a": d.a.tolist(),
                "b": d.b.tolist(),
                "inward": d.inward.tolist(),
                "count_offset_m": d.count_offset,
            }
            for d in layout.doors
        ],
        "queue": {"polygon": layout.zones[layout.queue_zone].tolist()},
        "floor": {"width": layout.width, "depth": layout.depth},
    }


def write_site(site: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(site, sort_keys=False))


def load_site(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _to_image(H_f2i: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h = np.column_stack([pts, np.ones(len(pts))]) @ H_f2i.T
    return h[:, :2] / h[:, 2:3]


def _in_front(H_f2i: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h = np.column_stack([pts, np.ones(len(pts))]) @ H_f2i.T
    return h[:, 2] > 1e-6


def _inside(px: np.ndarray, size) -> np.ndarray:
    return (px[:, 0] >= 0) & (px[:, 0] < size[0]) & (px[:, 1] >= 0) & (px[:, 1] < size[1])


def clip_polygon(poly: np.ndarray, w: float, h: float) -> np.ndarray:
    """Sutherland-Hodgman: clip a polygon to the image rectangle [0, w-1] x [0, h-1]."""

    def clip(pts, inside, cross):
        out = []
        for i in range(len(pts)):
            cur, prev = pts[i], pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cross(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cross(prev, cur))
        return out

    def at_x(x):
        return lambda p, q: np.array([x, p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0])])

    def at_y(y):
        return lambda p, q: np.array([p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]), y])

    pts = [np.asarray(p, dtype=float) for p in poly]
    for inside, cross in (
        (lambda p: p[0] >= 0, at_x(0.0)),
        (lambda p: p[0] <= w - 1, at_x(w - 1.0)),
        (lambda p: p[1] >= 0, at_y(0.0)),
        (lambda p: p[1] <= h - 1, at_y(h - 1.0)),
    ):
        pts = clip(pts, inside, cross)
        if not pts:
            return np.zeros((0, 2))
    return np.array(pts)


def _area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _fmt(pts) -> str:
    return ";".join(f"{round(x)};{round(y)}" for x, y in pts)


def analytics_config(site: dict) -> str:
    """nvdsanalytics config: per stream, a line-crossing rule per visible door and a queue ROI."""
    w, h = site["cameras"][0]["image_size"]
    out = [
        "[property]",
        "enable=1",
        f"config-width={w}",
        f"config-height={h}",
        "osd-mode=0",
        "display-font-size=12",
        "",
    ]
    for idx, cam in enumerate(site["cameras"]):
        if cam.get("image_to_floor") is None:
            continue  # load-only camera: no floor geometry to project
        size = cam["image_size"]
        H_f2i = np.linalg.inv(np.array(cam["image_to_floor"]))
        lines = []
        for door in site["doors"]:
            a, b, inward = (np.array(door[k], dtype=float) for k in ("a", "b", "inward"))
            off = inward * door.get("count_offset_m", 1.5)
            line = np.array([a + off, b + off])
            mid = line.mean(axis=0)
            direction = np.array([mid - inward * 1.0, mid + inward * 1.0])  # crossing inward counts as "in"
            pts = np.vstack([direction, line])
            if not _in_front(H_f2i, pts).all():
                continue
            px = _to_image(H_f2i, pts)
            if not _inside(px, size).all():
                continue
            lines.append(f"line-crossing-{door['name']}={_fmt(px)}")
        if lines:
            out += [
                f"[line-crossing-stream-{idx}]",
                "enable=1",
                *lines,
                "class-id=0",
                "extended=0",
                "mode=balanced",
                "",
            ]
        poly = np.array(site["queue"]["polygon"], dtype=float)
        if _in_front(H_f2i, poly).all():
            px = clip_polygon(_to_image(H_f2i, poly), size[0], size[1])
            if len(px) >= 3 and _area(px) >= 200:  # too small to hold a person: skip
                out += [
                    f"[roi-filtering-stream-{idx}]",
                    "enable=1",
                    f"roi-queue={_fmt(px)}",
                    "inverse-roi=0",
                    "class-id=0",
                    "",
                ]
    return "\n".join(out)
