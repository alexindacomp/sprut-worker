"""Commands delivered by PollCommands: bounds, digest and request_id dedup.

docs/node-registry.md 6: before starting a command the agent records its
request_id and digest durably for the boot, recomputes the digest from the
payload and never starts a command whose payload does not match it; a
redelivery with the same digest is ignored, the same request_id with another
digest is never started (reference ``agent_command_actions``, vectors
test-vectors/node-registry/agent-commands.json). A ProfileTask outside its
bounds is never hashed or run (section 3, Bounds).
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp

from sprut.v1 import registry_pb2
from sprut_worker.agent.canonical_json import CanonicalJsonError, JsonValue, object_hash
from sprut_worker.agent.collective_contract import message_violation
from sprut_worker.agent.contract import (
    BOOT_ID_PATTERN,
    DIGEST_PATTERN,
    GLOBAL_BATCH,
    IMAGE_DIGEST_PATTERN,
    LOCAL_BATCH_MIN,
    LOCAL_BATCH_QUANTUM,
    MAX_MEASURED_ITERATIONS,
    MAX_PROFILE_TASK_LOCAL_BATCHES,
    MAX_PROFILE_TASK_MICROBATCHES,
    MAX_REMEMBERED_REQUEST_IDS,
    MAX_SAFE_INTEGER,
    MAX_STRING_BYTES,
    MICROBATCHES,
    MIN_MEASURED_ITERATIONS,
    PROFILE_DEADLINE_MAX_MS,
    REQUEST_ID_PATTERN,
    TASK_PROFILE_SCHEMA_VERSION,
    TEXT_PATTERN,
    WARMUP_ITERATIONS,
)
from sprut_worker.agent.json_form import message_document

PROFILE_TASK_KIND: Final = "profile_task"
# S2 payloads (docs/collectives.md 2): Command oneof member -> kind of its JSON form.
COLLECTIVE_KINDS: Final = {
    "network_probe": "network_probe",
    "prepare_attempt": "attempt_plan",
    "start_attempt": "start_attempt",
    "abort_attempt": "abort_attempt",
}


class CommandAction(StrEnum):
    """What the agent does with one delivered command.

    The first four are the actions of the contract vectors; REFUSE is a
    command the agent cannot verify at all (unknown payload type, a payload
    outside its bounds): never run and, unlike REJECT, not reported.
    """

    START = "start"
    REJECT = "reject"
    IGNORE = "ignore"
    CONFLICT = "conflict"
    REFUSE = "refuse"


# --- JSON form and digest of a ProfileTask ------------------------------------


def _enum_prefix(type_name: str) -> str:
    """DeviceType -> DEVICE_TYPE_ (the type prefix of the enum's value names)."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", type_name).upper() + "_"


def _field_json(task: registry_pb2.ProfileTask, field: FieldDescriptor) -> JsonValue:
    value = getattr(task, field.name)
    enum_type = field.enum_type
    if enum_type is not None:
        prefix = _enum_prefix(enum_type.name)
        numbers = list(value) if field.is_repeated else [value]
        names: list[JsonValue] = []
        for number in numbers:
            if number not in enum_type.values_by_number:
                raise CanonicalJsonError("INVALID_JSON", f"{field.name}: unknown enum value")
            names.append(enum_type.values_by_number[number].name.removeprefix(prefix).lower())
        return names if field.is_repeated else names[0]
    if field.type == FieldDescriptor.TYPE_MESSAGE:
        raise CanonicalJsonError("INVALID_JSON", f"{field.name}: message fields have no JSON form")
    if field.is_repeated:
        return list(value)
    if isinstance(value, bool | int | str):
        return value
    raise CanonicalJsonError("INVALID_JSON", f"{field.name}: unsupported field type")


def profile_task_document(task: registry_pb2.ProfileTask) -> dict[str, JsonValue]:
    """The JSON form of section 6: kind profile_task and every field by its Protobuf name.

    Enums are their lowercase names without the type prefix, repeated fields
    arrays in order, integers numbers, default values included.
    """
    document: dict[str, JsonValue] = {"kind": PROFILE_TASK_KIND}
    for field in task.DESCRIPTOR.fields:
        document[field.name] = _field_json(task, field)
    return document


def profile_task_digest(task: registry_pb2.ProfileTask) -> str:
    """object_hash of the JSON form; Command.digest and benchmark_config_hash carry it."""
    return object_hash(profile_task_document(task), expected_kind=PROFILE_TASK_KIND)


# --- Bounds -------------------------------------------------------------------


def _string_ok(value: str) -> bool:
    return (
        len(value.encode("utf-8")) <= MAX_STRING_BYTES and TEXT_PATTERN.fullmatch(value) is not None
    )


def _values_ok(values: list[int], max_items: int, allowed: Callable[[int], bool]) -> bool:
    return (
        0 < len(values) <= max_items
        and len(set(values)) == len(values)
        and all(allowed(v) for v in values)
    )


def profile_task_violation(task: registry_pb2.ProfileTask, max_microbatch: int = 0) -> str | None:
    """The first bound of section 3/6 the task violates, or None.

    ``max_microbatch`` is the node's ResourceBudget.max_microbatch; 0 means
    the budget names no limit and only ``profiling.microbatches`` applies.
    """
    for name in ("task_hash", "model_hash", "data_hash", "dtype", "image_digest", "device_id"):
        if not _string_ok(getattr(task, name)):
            return name
    if not IMAGE_DIGEST_PATTERN.fullmatch(task.image_digest):
        return "image_digest"
    if task.device_type not in (registry_pb2.DEVICE_TYPE_CPU, registry_pb2.DEVICE_TYPE_CUDA):
        return "device_type"
    if task.ram_bytes > MAX_SAFE_INTEGER:
        return "ram_bytes"
    if task.vram_bytes > MAX_SAFE_INTEGER:
        return "vram_bytes"
    if not _values_ok(
        list(task.microbatches),
        MAX_PROFILE_TASK_MICROBATCHES,
        lambda v: v in MICROBATCHES and (max_microbatch == 0 or v <= max_microbatch),
    ):
        return "microbatches"
    if not _values_ok(
        list(task.local_batches),
        MAX_PROFILE_TASK_LOCAL_BATCHES,
        lambda v: LOCAL_BATCH_MIN <= v <= GLOBAL_BATCH and v % LOCAL_BATCH_QUANTUM == 0,
    ):
        return "local_batches"
    if task.warmup_iterations != WARMUP_ITERATIONS:
        return "warmup_iterations"
    if not MIN_MEASURED_ITERATIONS <= task.measured_iterations <= MAX_MEASURED_ITERATIONS:
        return "measured_iterations"
    if not 1 <= task.deadline_ms <= PROFILE_DEADLINE_MAX_MS:
        return "deadline_ms"
    return None


def command_key_ok(command: registry_pb2.Command) -> bool:
    """request_id and digest have their formats (bounds.formats)."""
    return (
        REQUEST_ID_PATTERN.fullmatch(command.request_id) is not None
        and DIGEST_PATTERN.fullmatch(command.digest) is not None
    )


# --- Durable request_id memory ---------------------------------------------------

LEDGER_KIND: Final = "agent_command_ledger"
LEDGER_SCHEMA_VERSION: Final = 1
_MAX_LEDGER_BYTES: Final = 1024 * 1024


class LedgerError(Exception):
    """The durable command memory cannot be read or written; no command may start."""


def state_dir_problem(path: Path) -> str | None:
    """Why ``path`` cannot hold the ledger, or None (#4 SEC-3).

    A directory (not a symlink) owned by the agent's uid that no group or
    other user can write: nobody else can replace the ledger and replay or
    hide a command.
    """
    try:
        info = os.lstat(path)
    except OSError:
        return f"the state directory {path} does not exist"
    if not stat.S_ISDIR(info.st_mode):
        return f"the state directory {path} is not a directory"
    if info.st_uid != os.geteuid():
        return f"the state directory {path} is not owned by the agent's user"
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f"the state directory {path} is writable by group or others"
    return None


class CommandLedger:
    """request_id -> Command.digest of the commands delivered in this boot, kept on disk.

    The file belongs to one boot_id; a file of another boot is replaced. At
    most ``capacity`` request_ids are kept (the oldest is forgotten first,
    like the coordinator's ``bounds.max_remembered_request_ids``). Each new
    request_id is written (temp file, fsync, rename, fsync of the directory)
    before ``decide`` returns, so the agent acts only on a recorded command.
    """

    def __init__(
        self, path: Path, boot_id: str, capacity: int = MAX_REMEMBERED_REQUEST_IDS
    ) -> None:
        if not BOOT_ID_PATTERN.fullmatch(boot_id):
            raise ValueError("boot_id is not a lowercase UUID")
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._path = path
        self._boot_id = boot_id
        self._capacity = capacity
        self._digests: dict[str, str] = {}

    def load(self) -> None:
        """Reads the file; a missing file or another boot's file starts empty."""
        raw = self._read()
        self._digests = {} if raw is None else self._parse(raw)

    def known_digest(self, request_id: str) -> str | None:
        return self._digests.get(request_id)

    def decide(self, request_id: str, digest: str, payload_digest: str | None) -> CommandAction:
        """The action for one delivery (reference agent_command_actions).

        ``payload_digest`` is the digest recomputed from the payload, None when
        the payload cannot be verified (REFUSE). A new request_id is recorded
        durably before the action is returned.
        """
        known = self._digests.get(request_id)
        if known is not None:
            return CommandAction.IGNORE if known == digest else CommandAction.CONFLICT
        self._digests[request_id] = digest
        while len(self._digests) > self._capacity:
            del self._digests[next(iter(self._digests))]
        try:
            self._write()
        except OSError as exc:
            del self._digests[request_id]
            raise LedgerError(f"cannot record the command in {self._path}") from exc
        if payload_digest is None:
            return CommandAction.REFUSE
        return CommandAction.START if payload_digest == digest else CommandAction.REJECT

    def _read(self) -> bytes | None:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            fd = os.open(self._path, flags)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise LedgerError(f"cannot open {self._path}") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_LEDGER_BYTES:
                raise LedgerError(f"{self._path} is not a regular file of at most 1 MiB")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(_MAX_LEDGER_BYTES + 1)
        except OSError as exc:
            raise LedgerError(f"cannot read {self._path}") from exc
        finally:
            os.close(fd)
        if len(raw) > _MAX_LEDGER_BYTES:
            raise LedgerError(f"{self._path} is larger than 1 MiB")
        return raw

    def _parse(self, raw: bytes) -> dict[str, str]:
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise LedgerError(f"{self._path} is not valid JSON") from exc
        if (
            not isinstance(document, dict)
            or document.get("kind") != LEDGER_KIND
            or document.get("schema_version") != LEDGER_SCHEMA_VERSION
            or not isinstance(document.get("boot_id"), str)
            or not isinstance(document.get("commands"), list)
        ):
            raise LedgerError(f"{self._path} is not an agent command ledger")
        if document["boot_id"] != self._boot_id:
            return {}
        digests: dict[str, str] = {}
        for entry in document["commands"]:
            if not isinstance(entry, dict) or set(entry) != {"request_id", "digest"}:
                raise LedgerError(f"{self._path} has a malformed command entry")
            request_id, digest = entry["request_id"], entry["digest"]
            if (
                not isinstance(request_id, str)
                or not isinstance(digest, str)
                or not REQUEST_ID_PATTERN.fullmatch(request_id)
                or not DIGEST_PATTERN.fullmatch(digest)
                or request_id in digests
            ):
                raise LedgerError(f"{self._path} has a malformed command entry")
            digests[request_id] = digest
        if len(digests) > self._capacity:
            raise LedgerError(f"{self._path} holds more commands than the capacity")
        return digests

    def _write(self) -> None:
        document = {
            "kind": LEDGER_KIND,
            "schema_version": LEDGER_SCHEMA_VERSION,
            "boot_id": self._boot_id,
            "commands": [{"request_id": r, "digest": d} for r, d in self._digests.items()],
        }
        data = json.dumps(document, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        temp = self._path.with_name(f".{self._path.name}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open(temp, flags, 0o600)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temp, self._path)
        directory = os.open(self._path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


# --- Gate: from a delivered Command to an action -----------------------------------


@dataclass(frozen=True)
class VerifiedProfileTask:
    """A ProfileTask whose payload matched its digest and was recorded for this boot.

    The input of a ProfileTaskHandler; ``digest`` is the benchmark_config_hash
    of every TaskProfile reported for it.
    """

    node_id: str
    boot_id: str
    request_id: str
    digest: str
    task: registry_pb2.ProfileTask


@dataclass(frozen=True)
class CollectiveCommand:
    """An S2 payload within its bounds with its JSON form and the digest delivered with it.

    ``payload`` is the Command oneof member (COLLECTIVE_KINDS); ``document``
    the JSON form whose object_hash was compared with ``digest``.
    """

    payload: str
    request_id: str
    digest: str
    message: Message
    document: dict[str, JsonValue]


@dataclass(frozen=True)
class Decision:
    action: CommandAction
    request_id: str
    # START and REJECT: the task (within its bounds) the report describes.
    task: VerifiedProfileTask | None = None
    # REFUSE/drop: why the command could not be verified (for the log only).
    detail: str = ""
    # The Command oneof member ("" without a payload).
    payload: str = ""
    # S2 payloads within their bounds (any action but REFUSE).
    collective: CollectiveCommand | None = None


class CommandGate:
    """Turns each delivered Command into one Decision, recording it in the ledger first."""

    def __init__(
        self, ledger: CommandLedger, node_id: str, boot_id: str, max_microbatch: int = 0
    ) -> None:
        self._ledger = ledger
        self._node_id = node_id
        self._boot_id = boot_id
        self._max_microbatch = max_microbatch

    def accept(self, command: registry_pb2.Command) -> Decision:
        """Raises LedgerError when the command cannot be recorded (nothing may run then)."""
        if not command_key_ok(command):
            # Without a well-formed request_id and digest the command cannot even be
            # remembered: it is dropped, never run.
            return Decision(CommandAction.REFUSE, command.request_id, detail="request_id or digest")
        payload = command.WhichOneof("payload") or ""
        if payload in COLLECTIVE_KINDS:
            return self._accept_collective(command, payload)
        payload_digest: str | None = None
        detail = ""
        task: VerifiedProfileTask | None = None
        if payload != "profile_task":
            detail = "unknown payload"
        else:
            violation = profile_task_violation(command.profile_task, self._max_microbatch)
            if violation is not None:
                detail = f"ProfileTask.{violation} outside its bounds"
            else:
                try:
                    payload_digest = profile_task_digest(command.profile_task)
                except CanonicalJsonError as exc:
                    detail = f"ProfileTask has no canonical form ({exc.category})"
                else:
                    task = VerifiedProfileTask(
                        self._node_id,
                        self._boot_id,
                        command.request_id,
                        command.digest,
                        command.profile_task,
                    )
        action = self._ledger.decide(command.request_id, command.digest, payload_digest)
        if action in (CommandAction.START, CommandAction.REJECT):
            return Decision(action, command.request_id, task)
        return Decision(action, command.request_id, detail=detail)

    def _accept_collective(self, command: registry_pb2.Command, payload: str) -> Decision:
        """Bounds, then the JSON form and its digest; out of bounds: never hashed or run."""
        message: Message = getattr(command, payload)
        kind = COLLECTIVE_KINDS[payload]
        collective: CollectiveCommand | None = None
        payload_digest: str | None = None
        detail = ""
        violation = message_violation(message)
        if violation is not None:
            detail = f"{violation} outside its bounds"
        else:
            try:
                document = message_document(message, kind)
                payload_digest = object_hash(document, expected_kind=kind)
            except CanonicalJsonError as exc:
                detail = f"{payload} has no canonical form ({exc.category})"
            else:
                collective = CollectiveCommand(
                    payload, command.request_id, command.digest, message, document
                )
        action = self._ledger.decide(command.request_id, command.digest, payload_digest)
        return Decision(
            action, command.request_id, detail=detail, payload=payload, collective=collective
        )


def profile_for(
    command: VerifiedProfileTask,
    status: registry_pb2.ProfileStatus.ValueType,
    reason_code: str,
    measured_at: Timestamp,
) -> registry_pb2.TaskProfile:
    """A TaskProfile without series for ``command``: the task fields, status and reason.

    Used for REJECTED (INTEGRITY_MISMATCH, refusals before measuring) and
    FAILED reports; a handler that measured fills ``series`` and peaks itself.
    """
    task = command.task
    profile = registry_pb2.TaskProfile(
        task_hash=task.task_hash,
        model_hash=task.model_hash,
        data_hash=task.data_hash,
        dtype=task.dtype,
        image_digest=task.image_digest,
        device_type=task.device_type,
        device_id=task.device_id,
        cpu_threads=task.cpu_threads,
        ram_bytes=task.ram_bytes,
        vram_bytes=task.vram_bytes,
        status=status,
        reason_code=reason_code,
    )
    profile.measured_at.CopyFrom(measured_at)
    return stamp_profile(command, profile)


def stamp_profile(
    command: VerifiedProfileTask, profile: registry_pb2.TaskProfile
) -> registry_pb2.TaskProfile:
    """Sets the identity fields of a report: schema version, node, boot, request, digest."""
    profile.schema_version = TASK_PROFILE_SCHEMA_VERSION
    profile.node_id = command.node_id
    profile.boot_id = command.boot_id
    profile.request_id = command.request_id
    profile.benchmark_config_hash = command.digest
    return profile
