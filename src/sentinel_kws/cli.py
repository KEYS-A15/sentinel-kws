"""Console entry point.

Subcommands land with their phases (see CLAUDE.md). The entry point exists from
the start so `uv run sentinel` is never a broken script in a released wheel.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from sentinel_kws import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sentinel",
        description="SentinelKWS: streaming keyword spotting on Speech Commands v0.02.",
    )
    parser.add_argument("--version", action="version", version=f"sentinel {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
