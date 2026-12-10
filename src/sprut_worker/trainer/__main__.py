"""The trainer child process: python -m sprut_worker.trainer run."""

import sys

from sprut_worker.trainer.child import main

raise SystemExit(main(sys.argv[1:]))
