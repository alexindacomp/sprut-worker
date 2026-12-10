"""The benchmark child process: python -m sprut_worker.benchmark run|probe."""

import sys

from sprut_worker.benchmark.child import main

raise SystemExit(main(sys.argv[1:]))
