"""Loader for the conformance vectors of the pinned sprut-contracts submodule.

Vector files live in contracts/test-vectors/<area>/ (contracts README, "Layout"):
either one JSON object per file (e.g. canonical-json/) or a file whose member
(usually "cases") is a list of named cases. Every case has a unique "name",
used as the pytest id.

A missing submodule is an error, never a skip: conformance must not pass
silently without its vectors.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "contracts"
VECTORS_DIR = CONTRACTS_DIR / "test-vectors"

Case = dict[str, Any]


class VectorError(Exception):
    """A vector file is missing or does not have the expected shape."""


def _require_contracts() -> None:
    if not (CONTRACTS_DIR / "VERSION").is_file() or not VECTORS_DIR.is_dir():
        raise VectorError("contracts/ is empty; run: git submodule update --init")


def contracts_version() -> str:
    """contracts/VERSION of the checked-out submodule."""
    _require_contracts()
    return (CONTRACTS_DIR / "VERSION").read_text(encoding="utf-8").strip()


def _resolve(relative: str) -> Path:
    _require_contracts()
    path = (VECTORS_DIR / relative).resolve()
    if not path.is_relative_to(VECTORS_DIR.resolve()):
        raise VectorError(f"{relative}: outside contracts/test-vectors")
    return path


def load(relative: str) -> dict[str, Any]:
    """Parses one vector file (path relative to contracts/test-vectors) as a JSON object."""
    path = _resolve(relative)
    try:
        # Plain utf-8, not utf-8-sig: the contracts forbid a BOM.
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VectorError(f"{relative}: {exc}") from exc
    if not isinstance(data, dict):
        raise VectorError(f"{relative}: top level is not a JSON object")
    return data


def _params(source: str, items: list[Case]) -> list[Any]:
    seen: set[str] = set()
    params = []
    for item in items:
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise VectorError(f"{source}: a case has no name")
        if name in seen:
            raise VectorError(f"{source}: duplicate case name {name!r}")
        seen.add(name)
        params.append(pytest.param(item, id=name))
    return params


def cases(
    relative: str, key: str = "cases", where: Callable[[Case], bool] | None = None
) -> list[Any]:
    """The cases under ``key`` of one vector file as pytest params (id = case name).

    ``where`` keeps only the cases it accepts; selecting nothing is an error,
    so a renamed member or a too narrow filter cannot pass vacuously.
    """
    items = load(relative).get(key)
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise VectorError(f"{relative}: {key!r} is not a list of objects")
    selected = [i for i in items if where is None or where(i)]
    if not selected:
        raise VectorError(f"{relative}: no cases selected under {key!r}")
    return _params(relative, selected)


def parametrize_cases(
    relative: str,
    key: str = "cases",
    where: Callable[[Case], bool] | None = None,
    argname: str = "case",
) -> pytest.MarkDecorator:
    """``pytest.mark.parametrize`` over :func:`cases`; the test gets one case dict."""
    return pytest.mark.parametrize(argname, cases(relative, key, where))


def files(directory: str) -> list[Any]:
    """Every *.json of one vector directory (one case per file) as pytest params."""
    path = _resolve(directory)
    names = sorted(p.name for p in path.glob("*.json"))
    if not names:
        raise VectorError(f"{directory}: no vector files")
    return _params(directory, [load(f"{directory}/{n}") for n in names])
