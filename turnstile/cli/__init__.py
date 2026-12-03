"""Command-line interface: `turnstile <command>` (or `python -m turnstile <command>`)."""

from __future__ import annotations

import argparse
import logging
import sys

from . import bench, evaluate, site

DESCRIPTION = """turnstile: every frame accounted for.

bench       clip, building, relay, run, sweep, soak, soak-report
evaluate    analytics, schedule-eval, audit
site        site-export, grab, calibrate, discover, onvif, probe-stream, budget
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turnstile", description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="<command>")
    for group in (bench, evaluate, site):
        group.register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        args.fn(args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
