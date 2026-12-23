"""Command line entry point. The service itself follows the spec (docs/spec.md)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pg_retrieve_agent import __version__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pg-retrieve-agent", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
