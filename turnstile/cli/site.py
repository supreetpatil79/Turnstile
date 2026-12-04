"""Site commands: cameras and recorders, calibration, site files, budget."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, fields
from pathlib import Path

from ..budget import Site
from ._common import parse_size


def cmd_site_export(args: argparse.Namespace) -> None:
    from ..site import export_site, write_site
    from ..world.layout import mall_atrium

    layout = mall_atrium()
    if args.from_render:
        video = Path(args.path_prefix) if args.path_prefix else Path(args.from_render).resolve()
        urls = {c.name: f"file://{video / (c.name + '.mp4')}" for c in layout.cameras}
    else:
        urls = {c.name: f"rtsp://{args.host}:{args.port}/{c.name}_sub" for c in layout.cameras}
    extra = {}
    if args.cams is not None:
        if args.from_render:
            raise SystemExit("--cams is for live cameras (the relay); a render has exactly its own cameras")
        if args.cams < len(layout.cameras):
            raise SystemExit(f"--cams must be at least the building's {len(layout.cameras)} cameras")
        extra = {
            f"cam{i:02d}": f"rtsp://{args.host}:{args.port}/cam{i:02d}_sub"
            for i in range(len(layout.cameras) + 1, args.cams + 1)
        }
    site = export_site(layout, urls, load_only=extra)
    if args.from_render:
        from ..sched.activity import calibrate_empty

        packets = json.loads((Path(args.from_render) / "packets.json").read_text())
        for cam in site["cameras"]:
            pk = packets[cam["id"]]
            cam["empty_bytes"] = round(calibrate_empty(pk["empty_sizes"], pk["empty_keys"]), 1)
    write_site(site, Path(args.out))
    print(args.out)


def cmd_grab(args: argparse.Namespace) -> None:
    from ..calibrate import grab

    w, h = grab(args.url, Path(args.out))
    print(f"{args.out} ({w}x{h})")


def cmd_calibrate(args: argparse.Namespace) -> None:
    from ..calibrate import image_size, parse_points, save_camera, serve, solve

    site = Path(args.site or "site/site.yaml")
    if args.points:
        size = args.size or (image_size(Path(args.image)) if args.image else None)
        if size is None:
            raise SystemExit("--points needs --size (or --image to read it from)")
        fit = solve(parse_points(args.points))
        print(json.dumps({k: v for k, v in fit.items() if k != "image_to_floor"}))
        save_camera(site, args.cam, args.url, size, fit["image_to_floor"])
        print(f"saved {args.cam} to {site}")
        return
    if not args.image:
        raise SystemExit("give --image (from `turnstile grab`) or --points")
    size = args.size or image_size(Path(args.image))
    serve(Path(args.image), args.cam, args.url, size, site, args.port, open_browser=not args.no_browser)


def cmd_discover(args: argparse.Namespace) -> None:
    from ..nvr import discover

    devices = discover(args.timeout, args.interface)
    if not devices:
        print("no ONVIF devices answered (on the camera network? multicast allowed?)")
    for d in devices:
        print(f"{d.name or '?':<24} {d.hardware or '':<20} {' '.join(d.xaddrs)}")


def cmd_onvif(args: argparse.Namespace) -> None:
    from ..nvr import mask, onvif_profiles

    password = os.environ.get(args.password_env) if args.password_env else None
    for profile in onvif_profiles(args.host, args.user, password, args.port):
        d = asdict(profile)
        d["uri"] = mask(d["uri"])
        print(json.dumps(d))


def cmd_probe_stream(args: argparse.Namespace) -> None:
    from ..nvr import probe_stream, report_dict, scrub

    for url in args.url:
        try:
            print(json.dumps(report_dict(probe_stream(url, args.seconds)), indent=1))
        except Exception as e:  # report and move on to the next camera
            print(json.dumps({"url": scrub(url), "error": scrub(str(e))}))


def cmd_budget(args: argparse.Namespace) -> None:
    from ..budget import budget, to_markdown

    b = budget(Site(**{f.name: getattr(args, f.name) for f in fields(Site)}))
    print(json.dumps(b, indent=1) if args.json else to_markdown(b))


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("site-export", help="write the synthetic building as a site file for the DeepStream app")
    p.add_argument("--out", default="site/site.yaml")
    p.add_argument("--host", default="127.0.0.1", help="where the cameras (or the fault relay) are reachable")
    p.add_argument("--port", type=int, default=9554, help="9554 = through the fault relay, 8554 = recorder direct")
    p.add_argument("--from-render", help="rendered clips (schedule-eval video dir) as file:// sources")
    p.add_argument("--path-prefix", help="where the rendered clips are mounted in the container, e.g. /media/world")
    p.add_argument(
        "--cams",
        type=int,
        help="total cameras on the relay; those past the building's own are load-only (no floor geometry)",
    )
    p.set_defaults(fn=cmd_site_export)

    p = sub.add_parser("grab", help="save one frame from a camera")
    p.add_argument("--url", required=True)
    p.add_argument("--out", default="frame.jpg")
    p.set_defaults(fn=cmd_grab)

    p = sub.add_parser("calibrate", help="image-to-floor homography from marked points, into the site file")
    p.add_argument("--cam", required=True)
    p.add_argument("--image", help="frame from `turnstile grab`; opens the point-marking page")
    p.add_argument("--points", help='headless: "u,v:x,y u,v:x,y ..." (pixels:metres, 4+ points)')
    p.add_argument("--size", type=parse_size, help="stream size WxH (read from --image if omitted)")
    p.add_argument("--url", help="camera stream URL to store with the calibration")
    p.add_argument("--site", help="site file to update (default site/site.yaml)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("discover", help="find ONVIF cameras and recorders on the local network")
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument("--interface", help="local IP of the interface on the camera network")
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("onvif", help="a camera's media profiles: encoder settings and RTSP URI")
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=80)
    p.add_argument("--user")
    p.add_argument("--password-env", help="environment variable holding the password (never on the command line)")
    p.set_defaults(fn=cmd_onvif)

    p = sub.add_parser("probe-stream", help="codec, size, fps, GOP, bitrate and VBR/CBR, without decoding")
    p.add_argument("--url", action="append", required=True, help="repeatable")
    p.add_argument("--seconds", type=float, default=20.0)
    p.set_defaults(fn=cmd_probe_stream)

    p = sub.add_parser("budget", help="bandwidth, storage and cost for a site")
    for f in fields(Site):
        default = f.default
        p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=type(default), default=default)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_budget)
