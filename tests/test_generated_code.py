"""Generated sprut.v1 code against the protos of the pinned sprut-contracts submodule.

Every contracts/proto/sprut/v1/*.proto has an importable message module and gRPC
module, and every service and rpc declared in the proto text is wired into the
generated client stub and server registration (no stale or missing codegen).
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from google.protobuf.descriptor import FieldDescriptor, MethodDescriptor, ServiceDescriptor
from google.protobuf.message import Message
from google.protobuf.message_factory import GetMessageClass

from tests.conformance import vectors

PROTO_DIR = vectors.CONTRACTS_DIR / "proto" / "sprut" / "v1"
GENERATED_DIR = vectors.REPO_ROOT / "src" / "sprut" / "v1"

_SERVICE = re.compile(r"^\s*service\s+(\w+)\s*\{", re.MULTILINE)
_RPC = re.compile(r"^\s*rpc\s+(\w+)\s*\(", re.MULTILINE)


def _protos() -> list[Path]:
    vectors.contracts_version()  # a missing submodule is an error, not an empty list
    found = sorted(PROTO_DIR.glob("*.proto"))
    if not found:
        raise vectors.VectorError(f"{PROTO_DIR}: no .proto files")
    return found


PROTOS = [pytest.param(p, id=p.stem) for p in _protos()]


def _block_end(text: str, start: int) -> int:
    """The index of the ``}`` that closes the block opened just before ``start``.

    Brace depth is counted, so an rpc with an options block (``rpc A(X) returns (Y)
    { option ...; }``) does not end the service body (#3 QR-1).
    """
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    raise vectors.VectorError(f"unbalanced braces after offset {start}")


def _services_in(text: str) -> dict[str, list[str]]:
    """service name -> rpc names, in declaration order, from proto text."""
    text = re.sub(r"//[^\n]*", "", text)
    services: dict[str, list[str]] = {}
    for match in _SERVICE.finditer(text):
        body = text[match.end() : _block_end(text, match.end())]
        services[match.group(1)] = _RPC.findall(body)
    return services


def _declared_services(proto: Path) -> dict[str, list[str]]:
    return _services_in(proto.read_text(encoding="utf-8"))


def _modules(proto: Path) -> tuple[ModuleType, ModuleType]:
    messages = importlib.import_module(f"sprut.v1.{proto.stem}_pb2")
    grpc_module = importlib.import_module(f"sprut.v1.{proto.stem}_pb2_grpc")
    return messages, grpc_module


def _message_class(descriptor: Any) -> type[Message]:
    return GetMessageClass(descriptor)


@dataclass(frozen=True)
class _Callable:
    kind: str
    path: str
    request_serializer: Any
    response_deserializer: Any


class _RecordingChannel:
    """Stands in for grpc.Channel: records how the stub binds each rpc, sends nothing."""

    def __init__(self) -> None:
        self.bound: dict[str, _Callable] = {}

    def _bind(self, kind: str, path: str, **kwargs: Any) -> object:
        self.bound[path] = _Callable(
            kind, path, kwargs["request_serializer"], kwargs["response_deserializer"]
        )
        return object()

    def unary_unary(self, path: str, **kwargs: Any) -> object:
        return self._bind("unary_unary", path, **kwargs)

    def unary_stream(self, path: str, **kwargs: Any) -> object:
        return self._bind("unary_stream", path, **kwargs)

    def stream_unary(self, path: str, **kwargs: Any) -> object:
        return self._bind("stream_unary", path, **kwargs)

    def stream_stream(self, path: str, **kwargs: Any) -> object:
        return self._bind("stream_stream", path, **kwargs)


class _RecordingServer:
    """Stands in for grpc.Server: records the registered method handlers, serves nothing."""

    def __init__(self) -> None:
        self.registered: dict[str, dict[str, Any]] = {}
        self.generic: list[Any] = []

    def add_generic_rpc_handlers(self, handlers: tuple[Any, ...]) -> None:
        self.generic.extend(handlers)

    def add_registered_method_handlers(self, service: str, handlers: dict[str, Any]) -> None:
        self.registered[service] = handlers


def _non_empty(cls: type[Message]) -> Message:
    """An instance of ``cls`` with one field of every kind set (not maps), so it serializes
    to non-empty bytes when the message has fields (#3 QR-5)."""
    message = cls()
    for f in message.DESCRIPTOR.fields:
        repeated = f.is_repeated
        if f.type == FieldDescriptor.TYPE_MESSAGE:
            assert f.message_type is not None
            if f.message_type.GetOptions().map_entry:
                continue
            if repeated:
                getattr(message, f.name).add()
            else:
                getattr(message, f.name).SetInParent()
            continue
        if f.type == FieldDescriptor.TYPE_STRING:
            value: Any = "x"
        elif f.type == FieldDescriptor.TYPE_BYTES:
            value = b"x"
        elif f.type == FieldDescriptor.TYPE_BOOL:
            value = True
        elif f.type in (FieldDescriptor.TYPE_FLOAT, FieldDescriptor.TYPE_DOUBLE):
            value = 1.5
        else:  # integers and enums (value 1 is a declared enum value or open enum)
            value = 1
        if repeated:
            getattr(message, f.name).append(value)
        else:
            setattr(message, f.name, value)
    return message


def test_services_in_counts_brace_depth_of_rpc_option_blocks() -> None:
    text = """
    service A {
      rpc First(X) returns (Y) { option deprecated = true; } // a } in a comment
      rpc Second(X) returns (Y);
    }
    service B { rpc Third(X) returns (Y) {} }
    """

    assert _services_in(text) == {"A": ["First", "Second"], "B": ["Third"]}


def _kind(method: MethodDescriptor) -> str:
    client = "stream" if method.client_streaming else "unary"
    server = "stream" if method.server_streaming else "unary"
    return f"{client}_{server}"


def test_every_generated_module_has_its_proto() -> None:
    generated = {p.name.removesuffix("_pb2.py") for p in GENERATED_DIR.glob("*_pb2.py")}

    assert generated == {p.stem for p in _protos()}


@pytest.mark.parametrize("proto", PROTOS)
def test_generated_modules_import_and_describe_their_proto(proto: Path) -> None:
    messages, grpc_module = _modules(proto)

    assert messages.DESCRIPTOR.name == f"sprut/v1/{proto.name}"
    assert messages.DESCRIPTOR.package == "sprut.v1"
    assert grpc_module.GRPC_GENERATED_VERSION


@pytest.mark.parametrize("proto", PROTOS)
def test_generated_services_match_the_proto_text(proto: Path) -> None:
    messages, _ = _modules(proto)
    descriptors: dict[str, ServiceDescriptor] = dict(messages.DESCRIPTOR.services_by_name)

    declared = _declared_services(proto)

    assert {name: [m.name for m in d.methods] for name, d in descriptors.items()} == declared


def _all_services() -> list[Any]:
    params = []
    for proto in _protos():
        for service in _declared_services(proto):
            params.append(pytest.param(proto, service, id=f"{proto.stem}.{service}"))
    if not params:
        raise vectors.VectorError(f"{PROTO_DIR}: no services declared")
    return params


@pytest.mark.parametrize(("proto", "service"), _all_services())
def test_client_stub_binds_every_rpc_to_its_path_and_messages(proto: Path, service: str) -> None:
    messages, grpc_module = _modules(proto)
    descriptor = messages.DESCRIPTOR.services_by_name[service]
    channel = _RecordingChannel()

    getattr(grpc_module, f"{service}Stub")(channel)

    assert set(channel.bound) == {f"/sprut.v1.{service}/{m.name}" for m in descriptor.methods}
    for method in descriptor.methods:
        bound = channel.bound[f"/sprut.v1.{service}/{method.name}"]
        request = _non_empty(_message_class(method.input_type))
        response = _non_empty(_message_class(method.output_type))
        assert bound.kind == _kind(method)
        wire = bound.request_serializer(request)
        assert wire == request.SerializeToString()
        assert _message_class(method.input_type).FromString(wire) == request
        decoded = bound.response_deserializer(response.SerializeToString())
        assert type(decoded) is type(response)
        assert decoded == response


@pytest.mark.parametrize(("proto", "service"), _all_services())
def test_servicer_registers_a_handler_for_every_rpc(proto: Path, service: str) -> None:
    messages, grpc_module = _modules(proto)
    descriptor = messages.DESCRIPTOR.services_by_name[service]
    servicer = getattr(grpc_module, f"{service}Servicer")()
    server = _RecordingServer()

    getattr(grpc_module, f"add_{service}Servicer_to_server")(servicer, server)

    handlers = server.registered[f"sprut.v1.{service}"]
    assert set(handlers) == {m.name for m in descriptor.methods}
    assert len(server.generic) == 1
    for method in descriptor.methods:
        handler = handlers[method.name]
        assert handler.request_streaming == method.client_streaming
        assert handler.response_streaming == method.server_streaming
        request = _non_empty(_message_class(method.input_type))
        response = _non_empty(_message_class(method.output_type))
        decoded = handler.request_deserializer(request.SerializeToString())
        assert type(decoded) is _message_class(method.input_type)
        assert decoded == request
        assert handler.response_serializer(response) == response.SerializeToString()
