"""Conformance: node registry request-limit vectors against the generated sprut.v1 messages.

The validation of these bounds belongs to the node agent (later issues); here
every vector must name a real field of the generated code with a matching
type, and every value the vectors call valid must fit that field on the wire.
"""

from __future__ import annotations

from typing import Any

from google.protobuf.descriptor import Descriptor, EnumDescriptor, FieldDescriptor
from google.protobuf.message import Message
from google.protobuf.message_factory import GetMessageClass

from sprut.v1 import collective_pb2, operator_pb2, registry_pb2
from tests.conformance import vectors

LIMITS = "node-registry/request-limits.json"

_INTEGER_TYPES = {
    FieldDescriptor.TYPE_INT32,
    FieldDescriptor.TYPE_INT64,
    FieldDescriptor.TYPE_UINT32,
    FieldDescriptor.TYPE_UINT64,
    FieldDescriptor.TYPE_SINT32,
    FieldDescriptor.TYPE_SINT64,
    FieldDescriptor.TYPE_FIXED32,
    FieldDescriptor.TYPE_FIXED64,
    FieldDescriptor.TYPE_SFIXED32,
    FieldDescriptor.TYPE_SFIXED64,
}


def _field(case: dict[str, Any]) -> tuple[Descriptor, FieldDescriptor]:
    message_name, field_name = case["field"].split(".")
    for module in (registry_pb2, collective_pb2, operator_pb2):
        message = module.DESCRIPTOR.message_types_by_name.get(message_name)
        if message is not None:
            return message, message.fields_by_name[field_name]
    raise AssertionError(f"{message_name} is not a message of the protos")


def _enum(field: FieldDescriptor) -> EnumDescriptor:
    assert field.enum_type is not None, f"{field.full_name} is not an enum field"
    return field.enum_type


def _value_kind(case: dict[str, Any]) -> str:
    (kind,) = case["value"].keys()
    assert isinstance(kind, str)
    return kind


@vectors.parametrize_cases(LIMITS)
def test_limit_names_a_generated_field_of_matching_type(case: dict[str, Any]) -> None:
    _, field = _field(case)
    kind = _value_kind(case)

    assert case["expected"] in {"valid", "invalid"}
    if kind in {"items", "values"}:
        assert field.is_repeated
    else:
        assert not field.is_repeated
    if kind == "string":
        assert field.type == FieldDescriptor.TYPE_STRING
    elif kind in {"integer", "values"}:
        assert field.type in _INTEGER_TYPES
    elif kind == "enum":
        assert field.type == FieldDescriptor.TYPE_ENUM
        assert case["value"]["enum"] in _enum(field).values_by_name
    elif kind == "enum_number":
        assert field.type == FieldDescriptor.TYPE_ENUM
        # A valid number is a value of the generated enum; an invalid one is none, or UNSPECIFIED.
        number = case["value"]["enum_number"]
        known = number in _enum(field).values_by_number
        assert known if case["expected"] == "valid" else (not known or number == 0)
    else:
        assert kind == "items", f"unknown value kind {kind!r}"


def _with_value(case: dict[str, Any]) -> Message:
    descriptor, field = _field(case)
    message = GetMessageClass(descriptor)()
    kind = _value_kind(case)
    value = case["value"][kind]
    container: Any = getattr(message, field.name)
    if kind == "items":
        for _ in range(value):
            if field.type == FieldDescriptor.TYPE_MESSAGE:
                container.add()
            elif field.type == FieldDescriptor.TYPE_STRING:
                container.append("")
            else:
                container.append(0)
    elif kind == "values":
        container.extend(value)
    elif kind == "enum":
        setattr(message, field.name, _enum(field).values_by_name[value].number)
    else:
        setattr(message, field.name, value)
    return message


@vectors.parametrize_cases(LIMITS, where=lambda case: case["expected"] == "valid")
def test_valid_limit_value_survives_the_wire(case: dict[str, Any]) -> None:
    _, field = _field(case)
    message = _with_value(case)
    kind = _value_kind(case)

    decoded = type(message).FromString(message.SerializeToString())

    assert decoded == message
    stored = getattr(decoded, field.name)
    if kind == "items":
        assert len(stored) == case["value"]["items"]
    elif kind == "values":
        assert list(stored) == case["value"]["values"]
    elif kind == "enum":
        assert _enum(field).values_by_number[stored].name == case["value"]["enum"]
    else:
        assert stored == case["value"][kind]
