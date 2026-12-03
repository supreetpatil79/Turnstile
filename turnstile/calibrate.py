"""Camera calibration: image -> floor homography from four or more marked points.

    python -m turnstile grab --url rtsp://nvr/cam01_sub --out cam01.jpg
    python -m turnstile calibrate --image cam01.jpg --cam cam01 --url rtsp://nvr/cam01_sub --site site/site.yaml
        opens a page: click a floor point in the image, type its floor position in metres, repeat (4+), save.
    python -m turnstile calibrate --cam cam01 --size 640x360 --points "112,300:2,1 530,310:6,1 ..." --site site.yaml
        headless, same fit.

Points should be on the floor (tile corners, column bases, door edges), spread across the view.
The fit is a normalised DLT; the report gives the reprojection error in metres per point, so a
mistyped coordinate shows up as the one large residual.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .site import load_site, write_site

log = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("calibrate.html")


def _normalise(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    h = np.column_stack([pts, np.ones(len(pts))]) @ T.T
    return h[:, :2], T


def fit_homography(image_pts: np.ndarray, floor_pts: np.ndarray) -> np.ndarray:
    """H with floor ~ H @ [u, v, 1]. Needs >= 4 points, no three collinear."""
    image_pts, floor_pts = np.asarray(image_pts, float), np.asarray(floor_pts, float)
    if len(image_pts) < 4 or len(image_pts) != len(floor_pts):
        raise ValueError("need at least 4 matching points")
    a, Ta = _normalise(image_pts)
    b, Tb = _normalise(floor_pts)
    rows = []
    for (u, v), (x, y) in zip(a, b, strict=True):
        rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
        rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
    _, _, vt = np.linalg.svd(np.array(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / H[2, 2]


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return h[:, :2] / h[:, 2:3]


def solve(points: list[dict]) -> dict:
    """points: [{"u":, "v":, "x":, "y":}, ...] -> homography + per-point residuals in metres."""
    img = np.array([[p["u"], p["v"]] for p in points], float)
    flo = np.array([[p["x"], p["y"]] for p in points], float)
    H = fit_homography(img, flo)
    res = np.linalg.norm(apply(H, img) - flo, axis=1)
    return {
        "image_to_floor": H.round(9).tolist(),
        "residual_m": res.round(3).tolist(),
        "rms_m": round(float(np.sqrt((res**2).mean())), 3),
        "n": len(points),
    }


def save_camera(site_path: Path, cam: str, url: str | None, size: tuple[int, int], H: list) -> None:
    empty: dict[str, Any] = {
        "site": "site",
        "fps": 25,
        "report_minutes": 15,
        "cameras": [],
        "doors": [],
        "queue": {"polygon": []},
    }
    site: dict[str, Any] = load_site(site_path) if site_path.exists() else empty
    entry = next((c for c in site["cameras"] if c["id"] == cam), None)
    if entry is None:
        entry = {"id": cam}
        site["cameras"].append(entry)
    if url:
        entry["url"] = url
    entry["image_size"] = list(size)
    entry["image_to_floor"] = H
    write_site(site, site_path)


def parse_points(text: str) -> list[dict]:
    """ "u,v:x,y u,v:x,y ..." """
    out = []
    for item in text.split():
        img, flo = item.split(":")
        u, v = (float(t) for t in img.split(","))
        x, y = (float(t) for t in flo.split(","))
        out.append({"u": u, "v": v, "x": x, "y": y})
    return out


def image_size(path: Path) -> tuple[int, int]:
    """Width and height of an image or video file."""
    import av

    with av.open(str(path)) as c:
        cc = c.streams.video[0].codec_context
        return cc.width, cc.height


def grab(url: str, out: Path) -> tuple[int, int]:
    """Save one decoded frame (after the first keyframe) as JPEG; return its size."""
    import av

    opts = {"rtsp_transport": "tcp"} if url.startswith("rtsp") else {}
    with av.open(url, options=opts, timeout=(10, 10)) as c:
        for frame in c.decode(video=0):
            if frame.key_frame:
                break
        size = (frame.width, frame.height)
        with av.open(str(out), "w", format="image2") as o:
            s = o.add_stream("mjpeg")
            s.width, s.height, s.pix_fmt = frame.width, frame.height, "yuvj420p"
            for pkt in s.encode(frame.reformat(format="yuvj420p")):
                o.mux(pkt)
    return size


def serve(
    image: Path,
    cam: str,
    url: str | None,
    size: tuple[int, int],
    site_path: Path,
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    img_b64 = base64.b64encode(image.read_bytes()).decode()
    page = (
        PAGE.read_text()
        .replace("__IMAGE__", img_b64)
        .replace("__CAM__", cam)
        .replace("__W__", str(size[0]))
        .replace("__H__", str(size[1]))
    )
    done = threading.Event()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                fit = solve(req["points"])
            except (ValueError, np.linalg.LinAlgError) as e:
                self._json(400, {"error": str(e)})
                return
            if self.path == "/save":
                save_camera(site_path, cam, url, size, fit["image_to_floor"])
                fit["saved"] = str(site_path)
                done.set()
            self._json(200, fit)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("calibrate %s: http://127.0.0.1:%d  (Ctrl-C to quit)", cam, port)
    if open_browser:
        webbrowser.open(f"http://127.0.0.1:{port}")
    try:
        done.wait()
        log.info("saved %s to %s", cam, site_path)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
