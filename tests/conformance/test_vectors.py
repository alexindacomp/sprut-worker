"""The conformance vector loader (tests/conformance/vectors.py) on a fake contracts tree.

Every shape problem must raise VectorError: a loader that skipped or returned
nothing would let a conformance test pass without its vectors.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.conformance import vectors


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checked-out contracts/ under a path with a space and Cyrillic; returns test-vectors/."""
    contracts = tmp_path / "рабочая копия" / "contracts"
    vectors_dir = contracts / "test-vectors"
    vectors_dir.mkdir(parents=True)
    (contracts / "VERSION").write_text("0.9.0\n", encoding="utf-8")
    monkeypatch.setattr(vectors, "CONTRACTS_DIR", contracts)
    monkeypatch.setattr(vectors, "VECTORS_DIR", vectors_dir)
    return vectors_dir


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _ids(params: list[Any]) -> list[str]:
    return [p.id for p in params]


def _values(params: list[Any]) -> list[Any]:
    return [p.values[0] for p in params]


def test_contracts_version_is_the_stripped_version_file(tree: Path) -> None:
    assert vectors.contracts_version() == "0.9.0"


_EVERY_ENTRY_POINT = [
    pytest.param(vectors.contracts_version, id="contracts_version"),
    pytest.param(lambda: vectors.load("area/v.json"), id="load"),
    pytest.param(lambda: vectors.cases("area/v.json"), id="cases"),
    pytest.param(lambda: vectors.parametrize_cases("area/v.json"), id="parametrize_cases"),
    pytest.param(lambda: vectors.files("area"), id="files"),
]


@pytest.mark.parametrize(
    ("has_version", "has_vectors"),
    [
        pytest.param(False, False, id="empty-submodule"),
        pytest.param(True, False, id="no-test-vectors"),
        pytest.param(False, True, id="no-version"),
    ],
)
@pytest.mark.parametrize("call", _EVERY_ENTRY_POINT)
def test_missing_submodule_is_an_error_not_a_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_version: bool,
    has_vectors: bool,
    call: Callable[[], object],
) -> None:
    contracts = tmp_path / "contracts"
    contracts.mkdir()
    if has_version:
        (contracts / "VERSION").write_text("0.9.0\n", encoding="utf-8")
    if has_vectors:
        (contracts / "test-vectors").mkdir()
    monkeypatch.setattr(vectors, "CONTRACTS_DIR", contracts)
    monkeypatch.setattr(vectors, "VECTORS_DIR", contracts / "test-vectors")

    with pytest.raises(vectors.VectorError, match="git submodule update --init"):
        call()


def test_load_reads_utf8_object_from_a_path_with_space_and_cyrillic(tree: Path) -> None:
    _write(tree / "узел сети" / "v.json", {"name": "Узел", "n": 1})

    assert vectors.load("узел сети/v.json") == {"name": "Узел", "n": 1}


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("../VERSION", id="parent-of-vectors"),
        pytest.param("area/../../VERSION", id="traversal-through-subdir"),
        pytest.param("../../outside.json", id="outside-contracts"),
    ],
)
def test_load_rejects_paths_outside_test_vectors(tree: Path, relative: str) -> None:
    _write(tree.parent.parent / "outside.json", {"cases": []})
    (tree / "area").mkdir()

    with pytest.raises(vectors.VectorError, match="outside contracts/test-vectors"):
        vectors.load(relative)


def test_load_rejects_an_absolute_path(tree: Path) -> None:
    outside = tree.parent.parent / "outside.json"
    _write(outside, {"cases": []})

    with pytest.raises(vectors.VectorError, match="outside contracts/test-vectors"):
        vectors.load(str(outside))


def test_load_rejects_a_symlink_escaping_test_vectors(tree: Path) -> None:
    outside = tree.parent.parent / "secret.json"
    _write(outside, {"cases": [{"name": "leak"}]})
    (tree / "area").mkdir()
    (tree / "area" / "link.json").symlink_to(outside)

    with pytest.raises(vectors.VectorError, match="outside contracts/test-vectors"):
        vectors.load("area/link.json")


def test_files_rejects_a_directory_symlink_escaping_test_vectors(tree: Path) -> None:
    outside = tree.parent.parent / "elsewhere"
    _write(outside / "a.json", {"name": "a"})
    (tree / "area").symlink_to(outside, target_is_directory=True)

    with pytest.raises(vectors.VectorError, match="outside contracts/test-vectors"):
        vectors.files("area")


def test_load_accepts_a_symlink_that_stays_inside_test_vectors(tree: Path) -> None:
    _write(tree / "area" / "real.json", {"cases": []})
    (tree / "area" / "alias.json").symlink_to(tree / "area" / "real.json")

    assert vectors.load("area/alias.json") == {"cases": []}


@pytest.mark.parametrize(
    ("content", "cause"),
    [
        pytest.param(None, FileNotFoundError, id="missing-file"),
        pytest.param('{"cases": [', json.JSONDecodeError, id="truncated-json"),
        pytest.param('\ufeff{"cases": []}', json.JSONDecodeError, id="utf8-bom"),
        pytest.param('[{"name": "a"}]', None, id="top-level-array"),
    ],
)
def test_load_rejects_unreadable_or_non_object_files(
    tree: Path, content: str | None, cause: type[Exception] | None
) -> None:
    # #3 QR-3: the error names the file and keeps the cause; OS and json message texts vary.
    if content is not None:
        (tree / "v.json").write_text(content, encoding="utf-8")

    with pytest.raises(vectors.VectorError) as exc:
        vectors.load("v.json")

    assert str(exc.value).startswith("v.json: ")
    if cause is None:
        assert exc.value.__cause__ is None
        assert str(exc.value) == "v.json: top level is not a JSON object"
    else:
        assert type(exc.value.__cause__) is cause


def test_cases_returns_named_params_in_file_order_filtered_by_where(tree: Path) -> None:
    items = [
        {"name": "b-first", "producer": True},
        {"name": "a-second", "producer": False},
        {"name": "c-third", "producer": True},
    ]
    _write(tree / "area" / "cases.json", {"cases": items})

    all_cases = vectors.cases("area/cases.json")
    producers = vectors.cases("area/cases.json", where=lambda c: c["producer"])

    assert _ids(all_cases) == ["b-first", "a-second", "c-third"]
    assert _values(all_cases) == items
    assert _ids(producers) == ["b-first", "c-third"]


def test_cases_reads_another_member_by_key(tree: Path) -> None:
    _write(tree / "s.json", {"cases": [{"name": "x"}], "scenarios": [{"name": "s1"}]})

    assert _ids(vectors.cases("s.json", key="scenarios")) == ["s1"]


@pytest.mark.parametrize(
    ("data", "match"),
    [
        pytest.param({"other": []}, "'cases' is not a list of objects", id="member-missing"),
        pytest.param({"cases": {"name": "a"}}, "'cases' is not a list of objects", id="not-a-list"),
        pytest.param(
            {"cases": [{"name": "a"}, "b"]}, "'cases' is not a list of objects", id="non-object"
        ),
        pytest.param({"cases": []}, "no cases selected", id="empty-list"),
        pytest.param(
            {"cases": [{"name": "a"}, {"name": "a"}]}, "duplicate case name 'a'", id="duplicate"
        ),
        pytest.param({"cases": [{"note": "unnamed"}]}, "a case has no name", id="no-name"),
        pytest.param({"cases": [{"name": ""}]}, "a case has no name", id="empty-name"),
        pytest.param({"cases": [{"name": 7}]}, "a case has no name", id="non-string-name"),
    ],
)
def test_cases_rejects_malformed_case_lists(tree: Path, data: Any, match: str) -> None:
    _write(tree / "v.json", data)

    with pytest.raises(vectors.VectorError, match=match) as exc:
        vectors.cases("v.json")

    assert str(exc.value).startswith("v.json: ")


def test_cases_rejects_a_filter_that_selects_nothing(tree: Path) -> None:
    _write(tree / "v.json", {"cases": [{"name": "a", "producer": False}]})

    with pytest.raises(vectors.VectorError, match="no cases selected under 'cases'"):
        vectors.cases("v.json", where=lambda c: c["producer"])


def test_parametrize_cases_parametrizes_the_named_argument(tree: Path) -> None:
    _write(tree / "v.json", {"cases": [{"name": "one"}, {"name": "two"}]})

    decorator = vectors.parametrize_cases("v.json", argname="vector")

    assert decorator.mark.name == "parametrize"
    assert decorator.mark.args[0] == "vector"
    assert _ids(decorator.mark.args[1]) == ["one", "two"]


def test_parametrize_cases_fails_at_collection_on_empty_selection(tree: Path) -> None:
    _write(tree / "v.json", {"cases": [{"name": "one"}]})

    with pytest.raises(vectors.VectorError, match="no cases selected"):
        vectors.parametrize_cases("v.json", where=lambda c: False)


def test_files_loads_every_json_file_sorted_by_name(tree: Path) -> None:
    # Written in reverse so that neither creation nor directory order is sorted.
    stems = ["e", "d", "c", "b", "a"]
    for stem in stems:
        _write(tree / "area" / f"{stem}.json", {"name": f"case-{stem}"})
    (tree / "area" / "README.md").write_text("not a vector", encoding="utf-8")

    params = vectors.files("area")

    assert _ids(params) == [f"case-{stem}" for stem in sorted(stems)]
    assert _values(params) == [{"name": f"case-{stem}"} for stem in sorted(stems)]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        pytest.param({}, "area: no vector files", id="empty-dir"),
        pytest.param({"README.md": "x"}, "area: no vector files", id="no-json"),
        pytest.param(
            {"a.json": {"name": "x"}, "b.json": {"name": "x"}},
            "area: duplicate case name 'x'",
            id="duplicate-name-across-files",
        ),
        pytest.param({"a.json": {"kind": "x"}}, "area: a case has no name", id="unnamed-file"),
        pytest.param({"a.json": ["x"]}, "area/a.json: top level is not a JSON object", id="array"),
    ],
)
def test_files_rejects_empty_or_malformed_directories(
    tree: Path, content: dict[str, Any], match: str
) -> None:
    (tree / "area").mkdir()
    for name, data in content.items():
        if isinstance(data, str):
            (tree / "area" / name).write_text(data, encoding="utf-8")
        else:
            _write(tree / "area" / name, data)

    with pytest.raises(vectors.VectorError, match=match):
        vectors.files("area")


def test_files_rejects_a_directory_outside_test_vectors(tree: Path) -> None:
    _write(tree.parent / "other" / "a.json", {"name": "a"})

    with pytest.raises(vectors.VectorError, match="outside contracts/test-vectors"):
        vectors.files("../other")
