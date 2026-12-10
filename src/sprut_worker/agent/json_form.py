"""The JSON form of Protobuf messages (docs/node-registry.md 6, docs/collectives.md 2).

Every field by its Protobuf name, default values included; enums as their
lowercase value names without the type prefix (``ENDPOINT_PURPOSE_GLOO`` ->
``gloo``); repeated fields as arrays in order; nested messages as objects
with all their fields; integers as numbers. A top-level document carries
``kind``. ``object_hash`` of this form is a command's digest, a plan's hash
and the AttemptPlan the trainer receives. ProfileTask keeps its own
converter (sprut_worker.agent.commands), which refuses nested messages.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from google.protobuf.descriptor import EnumDescriptor, FieldDescriptor
from google.protobuf.message import Message

from sprut_worker.agent.canonical_json import CanonicalJsonError, JsonValue


def enum_prefix(enum: EnumDescriptor) -> str:
    """NetworkBackend -> NETWORK_BACKEND_ (the type prefix of the enum's value names)."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", enum.name).upper() + "_"


def _scalar_json(field: Any, value: Any) -> JsonValue:
    enum = field.enum_type
    if enum is not None:
        if value not in enum.values_by_number:
            raise CanonicalJsonError("INVALID_JSON", f"{field.name}: unknown enum value")
        name: str = enum.values_by_number[value].name
        return name.removeprefix(enum_prefix(enum)).lower()
    if field.type == FieldDescriptor.TYPE_MESSAGE:
        return message_document(value)
    if isinstance(value, bool | int | str):
        return value
    raise CanonicalJsonError("INVALID_JSON", f"{field.name}: unsupported field type")


def message_document(message: Message, kind: str | None = None) -> dict[str, JsonValue]:
    """The JSON form of ``message``; with ``kind`` first when given (a top-level document)."""
    document: dict[str, JsonValue] = {} if kind is None else {"kind": kind}
    for field in message.DESCRIPTOR.fields:
        value = getattr(message, field.name)
        if field.is_repeated:
            document[field.name] = [_scalar_json(field, item) for item in value]
        else:
            document[field.name] = _scalar_json(field, value)
    return document


def _scalar_value(field: Any, value: Any) -> Any:
    enum = field.enum_type
    if enum is not None:
        if not isinstance(value, str):
            raise ValueError(f"{field.name} is not an enum name")
        member = enum.values_by_name.get(enum_prefix(enum) + value.upper())
        if member is None or value != value.lower():
            raise ValueError(f"{field.name}: unknown enum name {value!r}")
        return member.number
    if field.type == FieldDescriptor.TYPE_STRING:
        if not isinstance(value, str):
            raise ValueError(f"{field.name} is not a string")
        return value
    if field.type == FieldDescriptor.TYPE_BOOL:
        if not isinstance(value, bool):
            raise ValueError(f"{field.name} is not a boolean")
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field.name} is not an integer")
    return value


def fill_message(document: Mapping[str, Any], message: Message) -> None:
    """Sets ``message`` from its JSON form; ValueError for an unknown or mistyped member.

    A top-level ``kind`` is not a field and is skipped; a missing member keeps
    its default.
    """
    fields = message.DESCRIPTOR.fields_by_name
    for name, value in document.items():
        if name == "kind" and "kind" not in fields:
            continue
        field = fields.get(name)
        if field is None:
            raise ValueError(f"{message.DESCRIPTOR.name} has no field {name!r}")
        if field.type == FieldDescriptor.TYPE_MESSAGE:
            if field.is_repeated:
                if not isinstance(value, list):
                    raise ValueError(f"{name} is not an array")
                for item in value:
                    if not isinstance(item, Mapping):
                        raise ValueError(f"{name} has an item that is not an object")
                    fill_message(item, getattr(message, name).add())
            else:
                if not isinstance(value, Mapping):
                    raise ValueError(f"{name} is not an object")
                nested = getattr(message, name)
                nested.SetInParent()
                fill_message(value, nested)
        elif field.is_repeated:
            if not isinstance(value, list):
                raise ValueError(f"{name} is not an array")
            getattr(message, name).extend(_scalar_value(field, v) for v in value)
        else:
            try:
                setattr(message, name, _scalar_value(field, value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}: {exc}") from None
