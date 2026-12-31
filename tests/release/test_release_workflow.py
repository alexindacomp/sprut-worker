"""The image matrix of .github/workflows/release.yml, read as data: every published image has the
target, tag suffix, purpose and check script that belong together.

The dev container has no YAML library, so the ``strategy`` block is read by a small reader of the
YAML it uses (mappings, one list of mappings, plain and double-quoted scalars); anything else in
the block is an error, never ignored.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import pytest

from tests.conformance.vectors import CONTRACTS_DIR, REPO_ROOT

WORKFLOWS = REPO_ROOT / ".github" / "workflows"
_PAIR = re.compile(r"([A-Za-z_-]+):(?: (\"[^\"\\]*\"|[^\s\"'&*!|>%@`{\[#][^#]*))?")


def _block(name: str, text: str) -> list[tuple[int, str]]:
    """The (indent, content) lines of the only mapping called ``name``, without comments."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == f"{name}:"]
    assert len(starts) == 1, f"{name}: {len(starts)} times"
    outer = len(lines[starts[0]]) - len(lines[starts[0]].lstrip())
    block = []
    for line in lines[starts[0] + 1 :]:
        content = line.strip()
        if not content or content.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= outer:
            break
        block.append((indent, content))
    return block


def _parse(block: list[tuple[int, str]]) -> Any:
    """The value of a block; consumes the lines it reads."""
    indent = block[0][0]
    if block[0][1].startswith("- "):
        items = []
        while block and block[0][0] == indent:
            content = block[0][1]
            assert content.startswith("- "), content
            block[0] = (indent + 2, content[2:])
            items.append(_parse(block))
        return items
    mapping: dict[str, Any] = {}
    while block and block[0][0] == indent and not block[0][1].startswith("- "):
        content = block.pop(0)[1]
        pair = _PAIR.fullmatch(content)
        assert pair is not None, f"not understood: {content!r}"
        key, value = pair.groups()
        assert key not in mapping, f"{key} twice"
        if value is None:
            assert block, f"{key} without a value"
            assert block[0][0] > indent, f"{key} without a value"
            mapping[key] = _parse(block)
        else:
            mapping[key] = {"true": True, "false": False}.get(value, value.strip('"').rstrip())
    assert not block or block[0][0] < indent or block[0][1].startswith("- "), block[0]
    return mapping


@pytest.fixture(scope="module")
def strategy() -> dict[str, Any]:
    text = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    block = _block("strategy", text)
    value = _parse(block)
    assert block == []
    assert isinstance(value, dict)
    return value


def test_the_release_publishes_both_smoke_images(strategy: dict[str, Any]) -> None:
    assert strategy["matrix"] == {
        "include": [
            {
                "target": "diagnostic",
                "tag_suffix": "-diagnostic",
                "purpose": "diagnostic",
                "check": "scripts/check-diagnostic-image.sh",
            },
            {
                "target": "cuda-smoke",
                "tag_suffix": "-cuda-smoke",
                "purpose": "cuda_smoke",
                "check": "scripts/check-cuda-smoke-image.sh",
            },
        ]
    }


def test_a_failed_image_does_not_cancel_the_other_between_push_and_record(
    strategy: dict[str, Any],
) -> None:
    assert strategy["fail-fast"] is False


def test_every_published_image_can_be_built_checked_and_allowlisted(
    strategy: dict[str, Any],
) -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    stages = re.findall(r"^FROM \S+ AS (\S+)$", dockerfile, flags=re.MULTILINE)
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    profiles = {
        p["id"]: p
        for p in json.loads(
            (CONTRACTS_DIR / "registry" / "run-profiles.json").read_text(encoding="utf-8")
        )["profiles"]
    }

    images = strategy["matrix"]["include"]
    for image in images:
        check = REPO_ROOT / image["check"]
        assert image["target"] in stages
        assert check.is_file()
        assert os.access(check, os.X_OK), f"{check} is not executable"
        # The contracts allowlist an image only for a purpose with a defined run profile.
        assert profiles[image["purpose"]]["status"] == "normative"
        # CI builds and checks the same target with the same script before a release can start.
        assert re.search(rf"--target {re.escape(image['target'])}(?![\w-])", ci)
        assert re.search(rf"run: {re.escape(image['check'])} sprut-worker-{image['target']}:", ci)
    for key in ("target", "tag_suffix", "purpose", "check"):
        assert len({image[key] for image in images}) == len(images), f"{key} is shared"
    assert stages[-1] == "runtime"  # a build without --target is not a smoke image
