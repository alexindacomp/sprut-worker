"""Command line of the worker image.

Only ``version`` exists so far; the node agent/supervisor commands come later.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

from sprut import CONTRACTS_VERSION
from sprut_worker._version import __version__

PROG = "sprut-worker"


def version_text() -> str:
    """The output of ``version``: the worker and the contracts version, one per line."""
    return f"{PROG} {__version__}\nsprut-contracts {CONTRACTS_VERSION}\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="Sprut worker image.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    commands.add_parser("version", help="print the worker and contracts versions")
    return parser


def main(argv: Sequence[str] | None = None, stdout: TextIO | None = None) -> int:
    """Runs one command and returns its exit code (argparse exits with 2 on usage errors)."""
    args = _parser().parse_args(argv)
    out = sys.stdout if stdout is None else stdout
    if args.command == "version":
        out.write(version_text())
        return 0
    raise AssertionError(f"unhandled command {args.command!r}")  # pragma: no cover
