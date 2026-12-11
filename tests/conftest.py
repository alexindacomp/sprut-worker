"""Suite-wide fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.logging_state import preserved_logger


@pytest.fixture(autouse=True)
def _worker_logger_restored() -> Iterator[None]:
    """A test that runs ``sprut-worker agent`` leaves no logging setup behind (#4 QA)."""
    with preserved_logger():
        yield
