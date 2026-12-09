"""Entry point of the worker image: python -m sprut_worker <command>."""

from sprut_worker.cli import main

raise SystemExit(main())
