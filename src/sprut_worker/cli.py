"""Command line of the worker image.

``version`` prints the versions; ``agent --config <file>`` runs the node agent
(sprut_worker.agent) until it is stopped or its registration ends.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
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
    agent = commands.add_parser("agent", help="run the node agent (JSON logs on stderr)")
    agent.add_argument(
        "--config", required=True, type=Path, metavar="FILE", help="agent configuration (JSON)"
    )
    return parser


def main(argv: Sequence[str] | None = None, stdout: TextIO | None = None) -> int:
    """Runs one command and returns its exit code (argparse exits with 2 on usage errors)."""
    args = _parser().parse_args(argv)
    out = sys.stdout if stdout is None else stdout
    if args.command == "version":
        out.write(version_text())
        return 0
    if args.command == "agent":
        # Imported here so that ``version`` does not load gRPC and the TLS stack.
        from sprut_worker.agent.app import main as agent_main

        return agent_main(args.config)
    raise AssertionError(f"unhandled command {args.command!r}")  # pragma: no cover
