from __future__ import annotations

import importlib.util
import json
from types import ModuleType

import pytest

from tests.conformance.vectors import CONTRACTS_DIR


@pytest.fixture(scope="module")
def reference() -> ModuleType:
    """contracts/tools/validate.py: cuda_smoke_compute, cuda_smoke_run_verdict."""
    path = CONTRACTS_DIR / "tools" / "validate.py"
    spec = importlib.util.spec_from_file_location("sprut_contracts_validate", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The result schema refers to $defs of diagnostic-result.schema.json.
    sibling = "schemas/diagnostic-result.schema.json"
    module.SCHEMA_STORE[sibling] = json.loads((CONTRACTS_DIR / sibling).read_text(encoding="utf-8"))
    return module
