"""The CUDA smoke image's entry point: python3 -I -m sprut_worker.cuda_smoke cuda <nonce>.

The very first statement installs a SIGTERM handler, for the reason given in
sprut_worker/diagnostic/__main__.py (PID 1 of its container). It only records the signal; main()
replaces it with the run's StopFlag and then looks at the record.

os._exit instead of SystemExit: everything was written unbuffered, and the interpreter's
finalization would unload torch and the CUDA driver, which can outlast the stop grace or turn a
finished run into another exit status.
"""

import signal

_early_sigterms: list[int] = []
signal.signal(signal.SIGTERM, lambda signum, frame: _early_sigterms.append(signum))

import os  # noqa: E402
import sys  # noqa: E402

from sprut_worker.cuda_smoke.program import main  # noqa: E402

os._exit(main(sys.argv[1:], early_sigterms=_early_sigterms))
