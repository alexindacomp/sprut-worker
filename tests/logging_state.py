"""Keeps the ``sprut_worker`` logger as the test process configured it (#4 QA).

``sprut-worker agent`` (cli.main / app.main) calls configure_logging: one JSON
handler on stderr and propagate=False on the ``sprut_worker`` logger. Left like
that, ``caplog`` in every later test misses the agent's events. tests/conftest.py
restores the logger after every test with ``preserved_logger``.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator

WORKER_LOGGER = "sprut_worker"


@contextlib.contextmanager
def preserved_logger(name: str = WORKER_LOGGER) -> Iterator[logging.Logger]:
    """Restores the handlers, level and propagation of logger ``name`` on exit."""
    logger = logging.getLogger(name)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    try:
        yield logger
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate
