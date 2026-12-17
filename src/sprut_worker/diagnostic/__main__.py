"""The diagnostic image's entry point: python3 -I -m sprut_worker.diagnostic write <nonce>|read.

The program is PID 1 of its container, where a signal without a handler is dropped, so the very
first statement installs a SIGTERM handler (docs/diagnostic-protocol.md section 4 item 2), before
the program and its standard-library imports load. It only records the signal; main() replaces it
with the run's StopFlag and then looks at the record, so a SIGTERM in between is never lost.
"""

import signal

_early_sigterms: list[int] = []
signal.signal(signal.SIGTERM, lambda signum, frame: _early_sigterms.append(signum))

import sys  # noqa: E402

from sprut_worker.diagnostic.program import main  # noqa: E402

raise SystemExit(main(sys.argv[1:], early_sigterms=_early_sigterms))
