"""The diagnostic program (sprut-contracts docs/diagnostic-protocol.md section 4) against the
registry, the result schema, the diagnostic-runs vectors and the reference verdict of the pinned
contracts (tools/validate.py, standard library only)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from sprut_worker.diagnostic import program as p
from sprut_worker.diagnostic.program import Check, Mode, StopFlag
from tests.conformance.vectors import CONTRACTS_DIR, load, parametrize_cases

NONCE = "5f0c7b2a9e1d4c3b8a7f6e5d4c3b2a190817263544536271809a0b1c2d3e4f50"
SRC = Path(__file__).resolve().parents[2] / "src"
RUNS = "diagnostic-runs/cases.json"


@pytest.fixture(scope="module")
def reference() -> ModuleType:
    """contracts/tools/validate.py: schema_errors, diagnostic_compute, diagnostic_run_verdict."""
    path = CONTRACTS_DIR / "tools" / "validate.py"
    spec = importlib.util.spec_from_file_location("sprut_contracts_validate", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _registry(name: str) -> dict[str, Any]:
    data = json.loads((CONTRACTS_DIR / "registry" / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _schema() -> dict[str, Any]:
    path = CONTRACTS_DIR / "schemas" / "diagnostic-result.schema.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _vector(name: str) -> dict[str, Any]:
    case = next(c for c in load(RUNS)["cases"] if c["name"] == name)
    assert isinstance(case, dict)
    return case


def _verdict(reference: ModuleType, case_name: str, stdout: bytes, stderr: bytes) -> object:
    """The client's verdict on this output, everything else as in the passing vector."""
    case = copy.deepcopy(_vector(case_name))
    case["observed"].pop("stdout_base64", None)
    case["observed"]["stdout"] = stdout.decode("utf-8")
    case["observed"]["stderr"] = stderr.decode("utf-8")
    profile = next(x for x in _registry("run-profiles.json")["profiles"] if x["id"] == "diagnostic")
    namespace = _registry("ownership.json")["label_namespace"]
    verdict: object = reference.diagnostic_run_verdict(
        _registry("diagnostic-protocol.json"), _schema(), profile, case, namespace
    )
    return verdict


class FakeClock:
    """Monotonic time that moves only when the program sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []
        self.on_sleep: Callable[[int], None] = lambda count: None

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        self.on_sleep(len(self.sleeps))


class Failing(io.RawIOBase):
    def write(self, data: Any, /) -> int:
        raise OSError("closed")


def _run(
    argv: list[str],
    state_dir: Path,
    *,
    stop: StopFlag | None = None,
    stderr: p.BinarySink | None = None,
    stderr_closed: bool = False,
    sigterm_after_sleeps: int | None = 1,
) -> tuple[int, bytes, bytes, FakeClock]:
    """One run with a fake clock; SIGTERM arrives during the given sleep of the wait."""
    out = io.BytesIO()
    err = io.BytesIO() if stderr is None else stderr
    flag = StopFlag() if stop is None else stop
    clock = FakeClock()
    if sigterm_after_sleeps is not None:
        after = sigterm_after_sleeps

        def deliver(count: int) -> None:
            if count >= after:
                flag.request()

        clock.on_sleep = deliver
    code = p.run(
        argv,
        stdout=out,
        stderr=None if stderr_closed else err,
        stop=flag,
        state_dir=state_dir,
        clock=clock,
        sleep=clock.sleep,
    )
    return code, out.getvalue(), err.getvalue() if isinstance(err, io.BytesIO) else b"", clock


def _result(reference: ModuleType, stdout: bytes) -> dict[str, Any]:
    """The single result line: LF-terminated, strict JSON, valid and closed under the schema."""
    assert stdout.endswith(b"\n")
    assert stdout.count(b"\n") == 1
    value = reference.parse_hashable_bytes(stdout[:-1])
    assert isinstance(value, dict)
    schema = _schema()
    assert reference.schema_errors(value, schema, schema) == []
    assert list(value) == ["kind", "protocol_version", "mode", "checks"]
    run = next(
        r for r in _registry("diagnostic-protocol.json")["runs"] if r["mode"] == value["mode"]
    )
    assert list(value["checks"]) == run["checks"]
    for name, check in value["checks"].items():
        keys = ["status", "detail", "value"] if "value" in check else ["status", "detail"]
        assert list(check) == keys, name
        assert ("value" in check) == (check["status"] == "pass" and name == run["verified_value"])
        if check["status"] == "fail":
            assert check["detail"] != "ok"
            assert len(check["detail"]) <= 64
    return value


def _token(state_dir: Path, content: bytes) -> None:
    (state_dir / p.STATE_FILE_NAME).write_bytes(content)


# The constants are the registry's.


def test_constants_are_the_registry_values() -> None:
    proto = _registry("diagnostic-protocol.json")

    assert proto["protocol_version"] == p.PROTOCOL_VERSION
    assert proto["compute"]["seed_prefix"] == p.COMPUTE_SEED_PREFIX
    assert proto["compute"]["rounds"] == p.COMPUTE_ROUNDS
    assert proto["log_marker_prefix"] == p.LOG_MARKER_PREFIX
    assert proto["limits"]["self_stop_seconds"] == p.SELF_STOP_SECONDS
    assert str(p.STATE_DIR) == proto["state"]["mount_target"]
    assert str(p.STATE_DIR / p.STATE_FILE_NAME) == proto["state"]["file"]
    assert [m.value for m in Mode] == [r["mode"] for r in proto["runs"]]
    assert _schema()["properties"]["kind"]["const"] == p.RESULT_KIND


# Arguments (section 4 item 1).


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([], id="none"),
        pytest.param(["write"], id="write-without-nonce"),
        pytest.param(["read", NONCE], id="read-with-nonce"),
        pytest.param(["write", NONCE, "extra"], id="write-extra-argument"),
        pytest.param(["write", NONCE.upper()], id="uppercase-nonce"),
        pytest.param(["write", NONCE[:-1]], id="63-digits"),
        pytest.param(["write", NONCE + "0"], id="65-digits"),
        pytest.param(["write", NONCE + "\n"], id="nonce-with-line-end"),
        pytest.param(["write", " " + NONCE], id="nonce-with-space"),
        pytest.param(["write", "g" * 64], id="not-hex"),
        pytest.param(["write", chr(0xFF10) * 64], id="fullwidth-digits"),
        pytest.param(["WRITE", NONCE], id="uppercase-mode"),
        pytest.param(["read "], id="mode-with-space"),
        pytest.param(["--help"], id="help"),
        pytest.param([""], id="empty"),
    ],
)
def test_refused_arguments_print_nothing_on_stdout_and_exit_2(
    argv: list[str], tmp_path: Path
) -> None:
    _token(tmp_path, f"{NONCE}\n".encode())

    code, stdout, stderr, clock = _run(argv, tmp_path)

    assert code == p.EXIT_USAGE
    assert stdout == b""
    assert b"SPRUT_DIAGNOSTIC_LOG" not in stderr
    assert clock.sleeps == []


def test_accepted_arguments() -> None:
    assert p.parse_arguments(["read"]) == p.Request(Mode.READ)
    assert p.parse_arguments(["write", NONCE]) == p.Request(Mode.WRITE, NONCE)


# Compute (section 4.1).


@parametrize_cases(RUNS, where=lambda c: c["mode"] == "write" and c["expected"] == "pass")
def test_compute_equals_the_value_of_every_passing_write_vector(case: dict[str, Any]) -> None:
    line = case["observed"]["stdout"].split("\n", 1)[0]

    assert p.compute(case["nonce"]) == json.loads(line)["checks"]["compute"]["value"]


def test_compute_equals_the_reference_for_another_nonce(reference: ModuleType) -> None:
    nonce = "0" * 63 + "1"
    proto = _registry("diagnostic-protocol.json")

    expected = reference.diagnostic_compute(
        proto["compute"]["seed_prefix"], nonce, proto["compute"]["rounds"]
    )

    assert p.compute(nonce) == expected


# Passing runs: byte for byte the vectors, and the reference verdict passes.


def test_write_run_matches_the_write_pass_vector(reference: ModuleType, tmp_path: Path) -> None:
    code, stdout, stderr, _ = _run(["write", NONCE], tmp_path)

    vector = _vector("write-pass")["observed"]
    assert code == p.EXIT_STOPPED
    assert stdout == vector["stdout"].encode()
    assert stderr == vector["stderr"].encode()
    _result(reference, stdout)
    assert _verdict(reference, "write-pass", stdout, stderr) is None
    assert (tmp_path / p.STATE_FILE_NAME).read_bytes() == f"{NONCE}\n".encode()
    assert sorted(x.name for x in tmp_path.iterdir()) == [p.STATE_FILE_NAME]


def test_read_run_matches_the_read_pass_vector(reference: ModuleType, tmp_path: Path) -> None:
    _token(tmp_path, f"{NONCE}\n".encode())

    code, stdout, stderr, _ = _run(["read"], tmp_path)

    vector = _vector("read-pass")["observed"]
    assert code == p.EXIT_STOPPED
    assert stdout == vector["stdout"].encode()
    assert stderr == vector["stderr"].encode()
    assert _verdict(reference, "read-pass", stdout, stderr) is None


def test_write_then_read_on_one_state_directory(reference: ModuleType, tmp_path: Path) -> None:
    nonce = "a1" * 32
    assert _run(["write", nonce], tmp_path)[0] == p.EXIT_STOPPED

    code, stdout, _, _ = _run(["read"], tmp_path)

    assert code == p.EXIT_STOPPED
    assert _result(reference, stdout)["checks"]["state_read"]["value"] == nonce


def test_write_replaces_an_earlier_token_and_a_stale_temporary_file(tmp_path: Path) -> None:
    _token(tmp_path, b"old\n")
    (tmp_path / p.STATE_TMP_NAME).write_bytes(b"stale-and-longer-than-the-token" * 4)

    assert p.write_state(tmp_path, NONCE) == Check.passed()

    assert (tmp_path / p.STATE_FILE_NAME).read_bytes() == f"{NONCE}\n".encode()
    assert not (tmp_path / p.STATE_TMP_NAME).exists()


# Failed checks: a fail with a detail, never a crash; still one valid, closed result line.


def test_a_compute_error_fails_only_compute(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(nonce: str, rounds: int = p.COMPUTE_ROUNDS) -> str:
        raise MemoryError

    monkeypatch.setattr(p, "compute", broken)

    code, stdout, stderr, _ = _run(["write", NONCE], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert code == p.EXIT_STOPPED
    assert checks["compute"] == {"status": "fail", "detail": "compute_error"}
    assert checks["state_write"]["status"] == "pass"
    assert _verdict(reference, "write-pass", stdout, stderr) == "compute_failed"


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_write_without_a_state_directory(reference: ModuleType, tmp_path: Path, kind: str) -> None:
    state = tmp_path / "state"
    if kind == "file":
        state.write_bytes(b"")

    code, stdout, stderr, _ = _run(["write", NONCE], state)

    checks = _result(reference, stdout)["checks"]
    assert code == p.EXIT_STOPPED
    assert checks["state_write"] == {"status": "fail", "detail": "state_dir_missing"}
    assert checks["compute"]["status"] == "pass"
    assert _verdict(reference, "write-pass", stdout, stderr) == "state_write_failed"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to a read-only directory")
def test_write_to_a_directory_without_write_permission(
    reference: ModuleType, tmp_path: Path
) -> None:
    tmp_path.chmod(0o500)
    try:
        _, stdout, _, _ = _run(["write", NONCE], tmp_path)
    finally:
        tmp_path.chmod(0o700)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_write"] == {"status": "fail", "detail": "state_not_writable"}
    assert not (tmp_path / p.STATE_FILE_NAME).exists()


def test_a_readback_that_differs_fails_state_write(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(p, "_read_token", lambda path: b"0" * 64 + b"\n")

    _, stdout, _, _ = _run(["write", NONCE], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_write"] == {"status": "fail", "detail": "state_readback_mismatch"}


def test_a_readback_that_cannot_be_read_fails_state_write(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(path: Path) -> bytes:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(p, "_read_token", unreadable)

    _, stdout, _, _ = _run(["write", NONCE], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_write"] == {"status": "fail", "detail": "state_io_error"}


def test_write_never_follows_a_link_in_the_state_directory(
    reference: ModuleType, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    (state / p.STATE_TMP_NAME).symlink_to(outside)

    _, stdout, _, _ = _run(["write", NONCE], state)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_write"] == {"status": "fail", "detail": "state_io_error"}
    assert not outside.exists()


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_read_without_a_state_directory(reference: ModuleType, tmp_path: Path, kind: str) -> None:
    state = tmp_path / "state"
    if kind == "file":
        state.write_bytes(f"{NONCE}\n".encode())

    _, stdout, stderr, _ = _run(["read"], state)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_read"] == {"status": "fail", "detail": "state_dir_missing"}
    assert _verdict(reference, "read-pass", stdout, stderr) == "state_read_failed"


def test_read_without_a_token(reference: ModuleType, tmp_path: Path) -> None:
    code, stdout, _, _ = _run(["read"], tmp_path)

    assert code == p.EXIT_STOPPED
    checks = _result(reference, stdout)["checks"]
    assert checks["state_read"] == {"status": "fail", "detail": "state_missing"}
    assert checks["logs"] == {"status": "pass", "detail": "ok"}


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty"),
        pytest.param(NONCE.encode(), id="no-line-end"),
        pytest.param(f"{NONCE}\r\n".encode(), id="crlf"),
        pytest.param(f"{NONCE}\n\n".encode(), id="two-line-ends"),
        pytest.param(f"{NONCE}\nx".encode(), id="data-after-the-line"),
        pytest.param(f"{NONCE.upper()}\n".encode(), id="uppercase"),
        pytest.param(f"{NONCE[:-1]}\n".encode(), id="63-digits"),
        pytest.param(f" {NONCE}\n".encode(), id="leading-space"),
        pytest.param(f"{NONCE}\n".encode() * 1000, id="long"),
        pytest.param(b"\xff" * 64 + b"\n", id="not-ascii"),
    ],
)
def test_read_of_a_malformed_token(reference: ModuleType, tmp_path: Path, content: bytes) -> None:
    _token(tmp_path, content)

    _, stdout, _, _ = _run(["read"], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_read"] == {"status": "fail", "detail": "state_malformed"}


def test_read_of_a_token_that_is_not_a_regular_file(reference: ModuleType, tmp_path: Path) -> None:
    (tmp_path / p.STATE_FILE_NAME).mkdir()

    _, stdout, _, _ = _run(["read"], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_read"] == {"status": "fail", "detail": "state_malformed"}


def test_read_of_a_fifo_does_not_block(reference: ModuleType, tmp_path: Path) -> None:
    os.mkfifo(tmp_path / p.STATE_FILE_NAME)

    _, stdout, _, _ = _run(["read"], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_read"] == {"status": "fail", "detail": "state_malformed"}


def test_read_never_follows_a_link(reference: ModuleType, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(f"{NONCE}\n".encode())
    state = tmp_path / "state"
    state.mkdir()
    (state / p.STATE_FILE_NAME).symlink_to(outside)

    _, stdout, _, _ = _run(["read"], state)

    checks = _result(reference, stdout)["checks"]
    assert checks["state_read"] == {"status": "fail", "detail": "state_io_error"}


@pytest.mark.parametrize("sink", ["failing", "closed"])
def test_a_marker_that_cannot_be_written_fails_logs(
    reference: ModuleType, tmp_path: Path, sink: str
) -> None:
    code, stdout, _, _ = _run(
        ["write", NONCE], tmp_path, stderr=Failing(), stderr_closed=sink == "closed"
    )

    checks = _result(reference, stdout)["checks"]
    assert code == p.EXIT_STOPPED
    assert checks["logs"] == {"status": "fail", "detail": "stderr_write_failed"}
    assert checks["compute"]["status"] == "pass"
    assert checks["state_write"]["status"] == "pass"


@pytest.mark.parametrize("sink", ["failing", "closed"])
def test_a_result_that_cannot_be_written_exits_1_without_waiting(tmp_path: Path, sink: str) -> None:
    stdout = Failing() if sink == "failing" else None
    flag = StopFlag()
    clock = FakeClock()

    code = p.run(
        ["read"],
        stdout=stdout,
        stderr=io.BytesIO(),
        stop=flag,
        state_dir=tmp_path,
        clock=clock,
        sleep=clock.sleep,
    )

    assert code == p.EXIT_RESULT_NOT_WRITTEN
    assert clock.sleeps == []


# Stop (section 4 item 7) and a SIGTERM before the result line.


def test_without_sigterm_the_run_ends_by_itself_after_self_stop_seconds(tmp_path: Path) -> None:
    code, stdout, _, clock = _run(["write", NONCE], tmp_path, sigterm_after_sleeps=None)

    assert code == p.EXIT_SELF_STOPPED
    assert stdout.count(b"\n") == 1
    assert clock.now - 1000.0 == pytest.approx(p.SELF_STOP_SECONDS)
    assert max(clock.sleeps) <= p.STOP_POLL_SECONDS


def test_a_sigterm_while_waiting_ends_the_wait_within_one_poll() -> None:
    flag = StopFlag()
    clock = FakeClock()

    def deliver(count: int) -> None:
        if count >= 50:
            flag.request()

    clock.on_sleep = deliver

    code = p.wait_for_stop(flag, timeout=300, clock=clock, sleep=clock.sleep)

    assert code == p.EXIT_STOPPED
    assert len(clock.sleeps) == 50
    assert clock.now - 1000.0 <= 50 * p.STOP_POLL_SECONDS + 1e-9


def test_a_sigterm_that_arrived_before_the_wait_exits_at_once() -> None:
    flag = StopFlag()
    flag.request()
    clock = FakeClock()

    assert p.wait_for_stop(flag, timeout=300, clock=clock, sleep=clock.sleep) == p.EXIT_STOPPED
    assert clock.sleeps == []


@pytest.mark.parametrize("step", ["marker", "compute", "state"])
def test_a_sigterm_before_the_result_line_exits_0_without_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    flag = StopFlag()
    real_compute, real_write = p.compute, p.write_state

    class Marker(io.BytesIO):
        def flush(self) -> None:
            super().flush()
            if step == "marker":
                flag.request()

    def compute(nonce: str, rounds: int = p.COMPUTE_ROUNDS) -> str:
        if step == "compute":
            flag.request()
        return real_compute(nonce, rounds)

    def write_state(state_dir: Path, nonce: str) -> Check:
        if step == "state":
            flag.request()
        return real_write(state_dir, nonce)

    monkeypatch.setattr(p, "compute", compute)
    monkeypatch.setattr(p, "write_state", write_state)

    code, stdout, _, clock = _run(["write", NONCE], tmp_path, stop=flag, stderr=Marker())

    assert code == p.EXIT_STOPPED
    assert stdout == b""
    assert clock.sleeps == []


def test_the_handler_sets_the_flag_on_a_real_sigterm() -> None:
    flag = StopFlag()
    previous = signal.getsignal(signal.SIGTERM)
    try:
        flag.install()
        os.kill(os.getpid(), signal.SIGTERM)
        deadline = time.monotonic() + 5
        while not flag.requested() and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert flag.requested()


# The module as a process: python -m sprut_worker.diagnostic.


def _env() -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(SRC)}


@pytest.fixture
def process() -> Iterator[list[subprocess.Popen[bytes]]]:
    started: list[subprocess.Popen[bytes]] = []
    yield started
    for proc in started:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def test_the_process_answers_sigterm_with_exit_0_within_2_seconds(
    reference: ModuleType, process: list[subprocess.Popen[bytes]]
) -> None:
    # A read run: it writes nothing, whatever /sprut/state holds where the tests run.
    proc = subprocess.Popen(
        [sys.executable, "-m", "sprut_worker.diagnostic", "read"],
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    process.append(proc)
    assert proc.stdout is not None
    readable, _, _ = select.select([proc.stdout], [], [], 30)
    assert readable, "no result line within 30 s"
    line = proc.stdout.readline()
    _result(reference, line)

    proc.send_signal(signal.SIGTERM)
    start = time.monotonic()
    code = proc.wait(timeout=10)

    assert code == p.EXIT_STOPPED
    assert time.monotonic() - start < 2
    assert proc.stdout.read() == b""
    assert proc.stderr is not None
    assert proc.stderr.read() == b"SPRUT_DIAGNOSTIC_LOG read\n"


class _Streams:
    def __init__(self) -> None:
        self.buffer = io.BytesIO()


def test_main_treats_a_sigterm_recorded_before_it_as_a_stop_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, err = _Streams(), _Streams()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    previous = signal.getsignal(signal.SIGTERM)
    try:
        code = p.main(["write", NONCE], early_sigterms=[signal.SIGTERM])
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert code == p.EXIT_STOPPED
    assert out.buffer.getvalue() == b""
    assert err.buffer.getvalue() == b"SPRUT_DIAGNOSTIC_LOG write\n"


def test_the_process_keeps_a_sigterm_that_arrives_while_the_program_is_imported() -> None:
    # The signal is delivered when the program module is about to be imported: only the handler
    # that __main__ installs first can catch it (without one, SIGTERM kills the test process with
    # -15; in the container, as PID 1, it would be dropped and the stop would end in SIGKILL).
    probe = (
        "import os, runpy, signal, sys\n"
        "class Hook:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'sprut_worker.diagnostic.program':\n"
        "            sys.meta_path.remove(self)\n"
        "            os.kill(os.getpid(), signal.SIGTERM)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Hook())\n"
        "sys.argv = ['sprut_worker.diagnostic', 'read']\n"
        "runpy.run_module('sprut_worker.diagnostic', run_name='__main__', alter_sys=True)\n"
    )

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe],
        env=_env(),
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert done.returncode == p.EXIT_STOPPED, done.stderr
    assert done.stdout == b""
    assert done.stderr == b"SPRUT_DIAGNOSTIC_LOG read\n"


@pytest.mark.parametrize("argv", [[], ["write"], ["read", "extra"]])
def test_the_process_refuses_arguments_with_exit_2(argv: list[str]) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "sprut_worker.diagnostic", *argv],
        env=_env(),
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert done.returncode == p.EXIT_USAGE
    assert done.stdout == b""


def test_the_program_imports_only_the_standard_library() -> None:
    # -I -S: no environment, no site-packages (.pth files), as close to the image as a test gets.
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import sprut_worker.diagnostic.program\n"
        "names = {m.split('.')[0] for m in sys.modules}\n"
        "print('\\n'.join(sorted(names - set(sys.stdlib_module_names) - {'__main__'})))\n"
    )

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-S", "-c", probe],
        capture_output=True,
        timeout=30,
        check=True,
    )

    assert done.stdout.decode().split() == ["sprut_worker"]


# QA (#12): the output bounds of every path, the failure details and the writes of a run.

# Section 4.2: the suggested failure details, as listed in the doc (not machine-readable there).
SUGGESTED_DETAILS = [
    "compute_error",
    "state_dir_missing",
    "state_not_writable",
    "state_readback_mismatch",
    "state_io_error",
    "state_missing",
    "state_malformed",
    "stderr_write_failed",
]


def test_every_failure_detail_is_a_suggested_code_valid_in_both_modes(
    reference: ModuleType,
) -> None:
    # Section 4.2: lower_snake, at most 64 characters, never ok on a fail; schema $defs/detail.
    failures = [d for d in p.Detail if d is not p.Detail.OK]

    assert sorted(d.value for d in failures) == sorted(SUGGESTED_DETAILS)
    for detail in failures:
        failed = Check.failed(detail)
        write = _result(
            reference,
            p.result_line(Mode.WRITE, {"compute": failed, "state_write": failed, "logs": failed}),
        )
        read = _result(reference, p.result_line(Mode.READ, {"state_read": failed, "logs": failed}))
        assert write["checks"]["compute"] == {"status": "fail", "detail": detail.value}
        assert read["checks"]["state_read"] == {"status": "fail", "detail": detail.value}


def test_a_write_run_where_every_check_fails_prints_one_line_without_a_value(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Section 4 items 3, 4, 6 and 4.2: no check ends the run; compute.value only on a pass.
    def broken(nonce: str, rounds: int = p.COMPUTE_ROUNDS) -> str:
        raise ValueError("broken")

    monkeypatch.setattr(p, "compute", broken)

    code, stdout, _, _ = _run(["write", NONCE], tmp_path / "missing", stderr=Failing())

    checks = _result(reference, stdout)["checks"]
    assert code == p.EXIT_STOPPED
    assert checks == {
        "compute": {"status": "fail", "detail": "compute_error"},
        "state_write": {"status": "fail", "detail": "state_dir_missing"},
        "logs": {"status": "fail", "detail": "stderr_write_failed"},
    }
    assert _verdict(reference, "write-pass", stdout, b"") == "compute_failed"


def test_a_read_run_where_every_check_fails_prints_one_line_without_a_value(
    reference: ModuleType, tmp_path: Path
) -> None:
    _token(tmp_path, f"{NONCE}\n".encode() + b"\x00")

    code, stdout, _, _ = _run(["read"], tmp_path, stderr_closed=True)

    checks = _result(reference, stdout)["checks"]
    assert code == p.EXIT_STOPPED
    assert checks == {
        "state_read": {"status": "fail", "detail": "state_malformed"},
        "logs": {"status": "fail", "detail": "stderr_write_failed"},
    }
    assert _verdict(reference, "read-pass", stdout, b"") == "state_read_failed"


def _compute_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(nonce: str, rounds: int = p.COMPUTE_ROUNDS) -> str:
        raise RuntimeError("x" * 100_000)  # a long message must not reach any stream

    monkeypatch.setattr(p, "compute", broken)


_PATHS: dict[str, tuple[list[str], Callable[[Path, pytest.MonkeyPatch], object]]] = {
    "write-pass": (["write", NONCE], lambda d, m: None),
    "write-compute-error": (["write", NONCE], lambda d, m: _compute_error(m)),
    "write-state-dir-is-a-file": (["write", NONCE], lambda d, m: (d / "state").write_bytes(b"")),
    "read-pass": (["read"], lambda d, m: _token(d / "state", f"{NONCE}\n".encode())),
    "read-missing-token": (["read"], lambda d, m: None),
    "read-long-token": (["read"], lambda d, m: _token(d / "state", b"f" * 1_000_000)),
    "read-token-is-a-directory": (
        ["read"],
        lambda d, m: (d / "state" / "diagnostic-token").mkdir(),
    ),
}


@pytest.mark.parametrize("path", _PATHS)
def test_every_run_prints_one_bounded_line_and_only_the_marker_on_stderr(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    # Section 4 item 6 and section 5 limits: one line on stdout within stdout_max_bytes, nothing
    # else ever; stderr below 64 KiB and nothing on it but the marker (no traceback, no message).
    argv, arrange = _PATHS[path]
    state = tmp_path / "state"
    if path != "write-state-dir-is-a-file":
        state.mkdir()
    arrange(tmp_path, monkeypatch)
    limits = _registry("diagnostic-protocol.json")["limits"]

    code, stdout, stderr, _ = _run(argv, state)

    assert code == p.EXIT_STOPPED
    _result(reference, stdout)
    assert len(stdout) <= limits["stdout_max_bytes"]
    assert stderr == f"SPRUT_DIAGNOSTIC_LOG {argv[0]}\n".encode()
    assert len(stderr) < limits["stderr_max_bytes"]


def test_refused_arguments_write_only_one_usage_line_and_touch_no_state(tmp_path: Path) -> None:
    # Section 4 item 1: the arguments are judged before anything runs; item 6: stderr bounded.
    code, stdout, stderr, _ = _run(["write", NONCE, "x" * 100_000], tmp_path)

    assert code == p.EXIT_USAGE
    assert stdout == b""
    assert stderr.count(b"\n") == 1
    assert stderr.startswith(b"usage: ")
    assert b"x" * 64 not in stderr
    assert list(tmp_path.iterdir()) == []


def test_the_self_stop_counts_from_the_result_line_not_from_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Section 4 item 7: exit 3 when no SIGTERM arrives within self_stop_seconds AFTER the result.
    clock = FakeClock()
    out = io.BytesIO()
    real_compute = p.compute
    printed_at: list[float] = []

    def slow(nonce: str, rounds: int = p.COMPUTE_ROUNDS) -> str:
        clock.now += 250.0
        return real_compute(nonce, rounds)

    def first_sleep(count: int) -> None:
        if count == 1:
            printed_at.append(clock.now - clock.sleeps[0])

    monkeypatch.setattr(p, "compute", slow)
    clock.on_sleep = first_sleep

    code = p.run(
        ["write", NONCE],
        stdout=out,
        stderr=io.BytesIO(),
        stop=StopFlag(),
        state_dir=tmp_path,
        clock=clock,
        sleep=clock.sleep,
    )

    assert code == p.EXIT_SELF_STOPPED
    assert out.getvalue().count(b"\n") == 1
    assert printed_at == [1250.0]
    assert clock.now == pytest.approx(1250.0 + p.SELF_STOP_SECONDS)


def test_a_write_run_writes_nothing_outside_the_state_directory(
    reference: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Section 4 item 8: no path other than the state directory is written, also not through a link
    # an earlier run (or anyone with the volume) left at the token's final name.
    state = tmp_path / "state"
    state.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep\n")
    (state / p.STATE_FILE_NAME).symlink_to(outside)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    code, stdout, _, _ = _run(["write", NONCE], state)

    assert code == p.EXIT_STOPPED
    assert _result(reference, stdout)["checks"]["state_write"] == {"status": "pass", "detail": "ok"}
    token = state / p.STATE_FILE_NAME
    assert not token.is_symlink()
    assert token.read_bytes() == f"{NONCE}\n".encode()
    assert outside.read_bytes() == b"keep\n"
    assert list(cwd.iterdir()) == []
    assert sorted(x.name for x in tmp_path.iterdir()) == ["cwd", "outside", "state"]
    assert sorted(x.name for x in state.iterdir()) == [p.STATE_FILE_NAME]


def test_a_write_over_a_directory_at_the_token_name_fails_state_write(
    reference: ModuleType, tmp_path: Path
) -> None:
    # The rename cannot replace a directory: a fail with a detail, not a crash (section 4.2).
    (tmp_path / p.STATE_FILE_NAME).mkdir()

    code, stdout, _, _ = _run(["write", NONCE], tmp_path)

    checks = _result(reference, stdout)["checks"]
    assert code == p.EXIT_STOPPED
    assert checks["state_write"] == {"status": "fail", "detail": "state_io_error"}
    assert checks["compute"]["status"] == "pass"
