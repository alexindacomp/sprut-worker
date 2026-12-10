"""Canonical JSON and object_hash of in-memory values (sprut-contracts docs/canonical-json.md).

The agent hashes values it builds itself (the JSON form of a ProfileTask), so
only serialization is implemented, not parsing of received JSON text. The
restrictions of section 3 are enforced on the value: integers within
+/-(2^53-1), no floats, no lone surrogates, nesting at most 64 deep.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Final

type JsonValue = bool | int | str | Sequence[JsonValue] | Mapping[str, JsonValue] | None

MAX_SAFE_INTEGER: Final = 2**53 - 1
MAX_DEPTH: Final = 64
_KIND = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
_HASH = re.compile(r"[0-9a-f]{64}")
_SHORT_ESCAPES: Final = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


class CanonicalJsonError(ValueError):
    """A value outside the canonical JSON restrictions; ``category`` is the section 5 name."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(f"{category}: {message}")
        self.category = category


def _string(value: str, out: list[str]) -> None:
    out.append('"')
    for ch in value:
        cp = ord(ch)
        escaped = _SHORT_ESCAPES.get(ch)
        if escaped is not None:
            out.append(escaped)
        elif cp < 0x20:
            out.append(f"\\u{cp:04x}")
        elif 0xD800 <= cp <= 0xDFFF:
            raise CanonicalJsonError("INVALID_UNICODE", f"lone surrogate U+{cp:04X}")
        else:
            out.append(ch)
    out.append('"')


def _utf16_key(name: str) -> bytes:
    # Big-endian UTF-16 bytes compare like UTF-16 code units (RFC 8785 3.2.3).
    # surrogatepass: a lone surrogate in a name is reported by _string, not here.
    return name.encode("utf-16-be", "surrogatepass")


def _write(value: JsonValue, depth: int, out: list[str]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise CanonicalJsonError("INTEGER_OUT_OF_RANGE", "integer outside +/-(2^53-1)")
        out.append(str(value))
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError("NON_FINITE_NUMBER", "non-finite number")
        raise CanonicalJsonError("NON_INTEGER_NUMBER", "number with a fraction")
    elif isinstance(value, str):
        _string(value, out)
    elif isinstance(value, Mapping):
        if depth + 1 > MAX_DEPTH:
            raise CanonicalJsonError("DEPTH_LIMIT", f"nesting deeper than {MAX_DEPTH}")
        names = list(value.keys())
        if not all(isinstance(name, str) for name in names):
            raise CanonicalJsonError("INVALID_JSON", "object member name is not a string")
        out.append("{")
        for index, name in enumerate(sorted(names, key=_utf16_key)):
            if index:
                out.append(",")
            _string(name, out)
            out.append(":")
            _write(value[name], depth + 1, out)
        out.append("}")
    elif isinstance(value, list | tuple):  # not any Sequence: bytes are no JSON array
        if depth + 1 > MAX_DEPTH:
            raise CanonicalJsonError("DEPTH_LIMIT", f"nesting deeper than {MAX_DEPTH}")
        out.append("[")
        for index, item in enumerate(value):
            if index:
                out.append(",")
            _write(item, depth + 1, out)
        out.append("]")
    else:
        raise CanonicalJsonError("INVALID_JSON", f"unsupported type {type(value).__name__}")


def canonicalize(value: JsonValue) -> bytes:
    """The canonical text of ``value`` as UTF-8 bytes (no BOM)."""
    out: list[str] = []
    _write(value, 0, out)
    return "".join(out).encode("utf-8")


def object_hash(value: JsonValue, expected_kind: str | None = None) -> str:
    """Lowercase hex SHA-256 of the canonical form of ``value`` without its top-level "hash".

    ``value`` must be an object with a lower_snake_case ``kind`` (equal to
    ``expected_kind`` when given); a top-level ``hash`` member must be 64
    lowercase hex digits and is excluded from the hashed content.
    """
    if not isinstance(value, Mapping):
        raise CanonicalJsonError("INVALID_JSON", "object_hash requires a JSON object")
    kind = value.get("kind")
    if not isinstance(kind, str) or not _KIND.fullmatch(kind):
        raise CanonicalJsonError(
            "INVALID_KIND", "top-level kind is missing or not lower_snake_case"
        )
    if expected_kind is not None and kind != expected_kind:
        raise CanonicalJsonError("INVALID_KIND", "kind is not the expected one")
    if "hash" in value:
        stored = value["hash"]
        if not isinstance(stored, str) or not _HASH.fullmatch(stored):
            raise CanonicalJsonError("INVALID_HASH_MEMBER", "hash is not 64 lowercase hex digits")
    hashed = {name: member for name, member in value.items() if name != "hash"}
    return hashlib.sha256(canonicalize(hashed)).hexdigest()
