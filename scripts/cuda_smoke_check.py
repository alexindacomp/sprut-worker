#!/usr/bin/env python3
"""Runs a CUDA smoke image as a client does and measures it (sprut-contracts
docs/diagnostic-protocol.md section 7); helper of scripts/check-cuda-smoke-image.sh and
scripts/cuda-smoke-gpu.sh.

Standard library only; runs on the host (python3 -I) and needs docker (gpu-run: nvidia-smi too).
Options, names, labels and limits come from the pinned contracts (the ``cuda_smoke`` profile of
registry/run-profiles.json, registry/cuda-smoke-protocol.json) through scripts/diagnostic_check.py,
and the verdict is the contracts' reference ``cuda_smoke_run_verdict`` (tools/validate.py) on what
the engine reports. Only the container and the volume a run created are removed, always.

Subcommands:
  image-config <version>          checks the image inspect (JSON on stdin)
  limit-options                   the profile's options without --gpus, --mount and --name, for
                                  docker run of a check command (NUL-separated)
  create-options <volume> <gpus>  docker create options of a run, <gpus> as in --gpus
                                  (NUL-separated)
  no-gpu-run <image>              a run without --gpus, the only difference from the profile: the
                                  verdict must be cuda_device_failed
  gpu-run <image> [--gpus-all]    the real run on the first GPU nvidia-smi lists
"""

from __future__ import annotations

import importlib.util
import json
import secrets
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any


def _shared() -> ModuleType:
    path = Path(__file__).resolve().with_name("diagnostic_check.py")
    spec = importlib.util.spec_from_file_location("diagnostic_check", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


shared = _shared()
CheckError = shared.CheckError

IMAGE = shared.ImageSpec(
    protocol="registry/cuda-smoke-protocol.json",
    module="sprut_worker.cuda_smoke",
    title="sprut-worker-cuda-smoke",
    protocol_label="io.github.alexindacomp.sprut-worker.cuda-smoke.protocol-version",
)
MODE = "cuda"
PER_RUN_OPTIONS = ("--gpus", "--mount", "--name")
# The GPU of a run without one, only to complete what the reference verdict compares.
NO_GPU = "GPU-00000000-0000-0000-0000-000000000000"
MIB = 1024 * 1024
POLL_SECONDS = 0.25


def image_config(inspect: Any, version: str) -> list[str]:
    """The shared rules (section 2.1 rule 1), and no NVIDIA_* variable (section 7.2 item 2)."""
    found: list[str] = shared.image_config(inspect, version, IMAGE)
    nvidia = [e for e in inspect[0]["Config"].get("Env") or [] if e.startswith("NVIDIA_")]
    if nvidia:
        raise CheckError(f"the image sets {nvidia}")
    return [*found, "no NVIDIA_* variable in Env"]


def _profile_without(options: tuple[str, ...]) -> dict[str, Any]:
    profile: dict[str, Any] = dict(shared.run_profile("cuda_smoke"))
    groups = profile["docker_run_options"]
    if missing := set(options) - {g[0] for g in groups}:
        raise CheckError(f"the cuda_smoke profile has no {sorted(missing)}")
    profile["docker_run_options"] = [g for g in groups if g[0] not in options]
    return profile


def limit_options() -> list[str]:
    options: list[str] = shared.expand_options(_profile_without(PER_RUN_OPTIONS), {})
    return options


def create_options(volume: str, gpus: str | None) -> list[str]:
    """``docker create`` options of one run; without ``gpus`` the --gpus group is left out."""
    state = shared._json(IMAGE.protocol)["state"]
    shared._matches(state["volume_name_pattern"], volume, "volume name")
    parameters = {
        "state_mount": f"type=volume,source={volume},target={state['mount_target']}",
        "cuda_container_name": f"{volume}-{MODE}",
    }
    profile = _profile_without(("--gpus",) if gpus is None else ())
    if gpus is not None:
        parameters["gpus"] = gpus
    options: list[str] = shared.expand_options(profile, parameters)
    return options


@dataclass(frozen=True)
class Gpu:
    """One GPU as nvidia-smi lists it."""

    uuid: str
    name: str
    driver: str


@dataclass(frozen=True)
class Selection:
    """The GPU request of a run and what the client recorded for it (section 7.2)."""

    gpus: str | None  # the value of --gpus; None: a run without a GPU
    uuid: str
    platform: str = "linux"
    listed: int = 1


def select(listed: list[Gpu], *, gpus_all: bool) -> Selection:
    """Linux: the first listed GPU by UUID; WSL2: all, and only while exactly one is listed."""
    if not listed:
        raise CheckError("nvidia-smi lists no GPU")
    if not gpus_all:
        return Selection(f"device={listed[0].uuid}", listed[0].uuid, listed=len(listed))
    if len(listed) != 1:
        raise CheckError(
            f"gpu_selection_unsupported: --gpus-all needs one listed GPU, not {len(listed)}"
        )
    return Selection("all", listed[0].uuid, platform="windows_wsl2")


@dataclass
class Run:
    """What one run showed: the reference verdict (None: pass) and the measurements."""

    verdict: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    stderr: str = ""
    start_error: str = ""
    result_seconds: float | None = None
    stop_seconds: float | None = None
    exit_code: int | None = None
    cgroup: dict[str, int] = field(default_factory=dict)
    gpu_memory: list[int] = field(default_factory=list)  # MiB in use: before, then samples


def _command(*argv: str, timeout: float = 120) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(argv, capture_output=True, timeout=timeout, check=False)  # noqa: S603
    except FileNotFoundError as exc:
        raise CheckError(f"{argv[0]} is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise CheckError(f"no answer within {timeout:.0f} s: {' '.join(argv[:3])}") from exc


def _text(data: bytes) -> str:
    return data.decode("utf-8", "replace").strip()


def _docker(*args: str) -> str:
    done = _command("docker", *args)
    if done.returncode != 0:
        raise CheckError(f"docker {args[0]}: {_text(done.stderr)}")
    return _text(done.stdout)


def _inspect(kind: str, name: str) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(_docker(kind, "inspect", name))[0]
    return document


def _nvidia_smi(query: str) -> list[list[str]]:
    done = _command("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits")
    if done.returncode != 0:
        raise CheckError(f"nvidia-smi: {_text(done.stdout + done.stderr)}")
    lines = done.stdout.decode("utf-8", "replace").splitlines()
    return [[value.strip() for value in line.split(",")] for line in lines if line.strip()]


def list_gpus() -> list[Gpu]:
    return [Gpu(*row) for row in _nvidia_smi("uuid,name,driver_version")]


def _gpu_memory(uuid: str) -> list[int]:
    """MiB in use on the GPU; empty where nvidia-smi does not say (it is only informational)."""
    try:
        rows = _nvidia_smi("uuid,memory.used")
    except CheckError:
        return []
    return [int(used) for name, used in rows if name == uuid and used.isdecimal()]


def read_cgroup(container: str, pid: int) -> dict[str, int]:
    """Peaks and current values of the container's cgroup (v2), read while it still runs: from the
    host's /sys/fs/cgroup, else through docker exec. A value the kernel does not have is absent."""
    directory = None
    try:
        line = Path(f"/proc/{pid}/cgroup").read_text(encoding="ascii").strip()
        # Another PID namespace (docker in a VM) could name another process: the id must match.
        if line.startswith("0::") and container in line:
            directory = Path("/sys/fs/cgroup" + line.removeprefix("0::"))
    except OSError:
        pass

    def read(name: str) -> str:
        if directory is not None and directory.is_dir():
            try:
                return (directory / name).read_text(encoding="ascii")
            except OSError:
                return ""
        return _text(_command("docker", "exec", container, "cat", f"/sys/fs/cgroup/{name}").stdout)

    # pids.peak first: docker exec adds a process.
    values = {name: read(name).strip() for name in ("pids.peak", "memory.peak")}
    for name, keys in (("memory.stat", ("anon", "file")), ("cpu.stat", ("usage_usec",))):
        for line in read(name).splitlines():
            key, _, value = line.partition(" ")
            if key in keys:
                values[f"{name} {key}"] = value
    return {name: int(value) for name, value in values.items() if value.isdecimal()}


def smoke(image: str, selection: Selection) -> Run:
    """One run, step by step as section 5 with the limits of section 7.5."""
    protocol = shared._json(IMAGE.protocol)
    limits = protocol["limits"]
    run = Run()
    nonce = secrets.token_hex(32)
    volume = f"sprut-diag-{secrets.token_hex(16)}"
    inspected = _inspect("image", image)
    options = create_options(volume, selection.gpus)
    if _command("docker", "volume", "inspect", volume).returncode == 0:
        raise CheckError(f"volume {volume} exists already; not touched")
    _docker("volume", "create", *shared.volume_options(), volume)
    container = ""
    try:
        container = _docker("create", *options, inspected["Id"], MODE, nonce)
        observed = shared.observed_container(_inspect("container", container))
        if selection.gpus is None:
            if observed["device_requests"]:
                raise CheckError(f"a run without --gpus requests {observed['device_requests']}")
            # The only difference from the profile; the rest is judged as in a real run.
            observed["device_requests"] = [
                {
                    "driver": "",
                    "count": 0,
                    "device_ids": [selection.uuid],
                    "capabilities": [["gpu"]],
                    "options": None,
                }
            ]
        case = {
            "mode": MODE,
            "nonce": nonce,
            "recorded": {
                "image_id": inspected["Id"],
                "volume": volume,
                "container_name": f"{volume}-{MODE}",
                "gpu_device": selection.uuid,
                "gpu_selection": selection.platform,
                "listed_gpus": selection.listed,
            },
            "create_labels": shared.labels(),
            "observed": {
                "image": shared.observed_image(inspected),
                "container": observed,
                **_observe(container, selection, limits, run),
            },
        }
        run.verdict = _reference_verdict(protocol, case)
    finally:
        if container:
            _command("docker", "rm", "-f", "-v", container)
        _command("docker", "volume", "rm", volume)
    return run


def _observe(
    container: str, selection: Selection, limits: dict[str, int], run: Run
) -> dict[str, Any]:
    """Starts the container, waits for the result line, measures, stops it; ``observed`` of the
    reference verdict."""
    if selection.gpus is not None:
        run.gpu_memory += _gpu_memory(selection.uuid)[:1]
    started = time.monotonic()
    done = _command("docker", "start", container)
    if done.returncode != 0:
        run.start_error = _text(done.stderr)
    else:
        while time.monotonic() - started < limits["result_timeout_seconds"]:
            stdout = _command("docker", "logs", container).stdout
            if b"\n" in stdout or len(stdout) > limits["stdout_max_bytes"]:
                run.result_seconds = time.monotonic() - started
                break
            if not _inspect("container", container)["State"]["Running"]:
                break
            if selection.gpus is not None:
                run.gpu_memory += _gpu_memory(selection.uuid)[:1]
            time.sleep(POLL_SECONDS)
        if selection.gpus is not None:
            run.gpu_memory += _gpu_memory(selection.uuid)[:1]
    before = _inspect("container", container)["State"]
    if before["Running"]:
        run.cgroup = read_cgroup(container, before["Pid"])
        stopping = time.monotonic()
        _docker("stop", "-t", str(limits["stop_timeout_seconds"]), container)
        run.stop_seconds = time.monotonic() - stopping
    after = _inspect("container", container)["State"]
    logs = _command("docker", "logs", container)
    run.exit_code = after["ExitCode"]
    run.stderr = logs.stderr.decode("utf-8", "replace")
    try:
        run.result = json.loads(logs.stdout)
    except ValueError:
        run.result = {}
    return {
        "stdout": logs.stdout.decode("utf-8", "replace"),
        "stderr": run.stderr,
        "oom_killed": after["OOMKilled"],
        "exited_before_stop": not before["Running"],
        "running_after_stop": after["Running"],
        "exit_code": after["ExitCode"],
        "start_refused": bool(run.start_error),
    }


def _reference_verdict(protocol: dict[str, Any], case: dict[str, Any]) -> str | None:
    reference = shared._reference()
    sibling = "schemas/diagnostic-result.schema.json"  # $ref of the result schema
    reference.SCHEMA_STORE[sibling] = shared._json(sibling)
    verdict: str | None = reference.cuda_smoke_run_verdict(
        protocol,
        shared._json("schemas/cuda-smoke-result.schema.json"),
        shared.run_profile("cuda_smoke"),
        case,
        shared._ownership()["label_namespace"],
    )
    return verdict


def table(run: Run) -> str:
    """The verdict and every measurement next to the limit it is held against."""
    limits = shared._json(IMAGE.protocol)["limits"]
    profile = shared.run_profile("cuda_smoke")["limits"]
    checks = run.result.get("checks", {})
    device = run.result.get("device", {})
    cgroup = run.cgroup

    def shown(value: float | None, unit: str, scale: float = 1, digits: int = 0) -> str:
        return "n/a" if value is None else f"{value / scale:.{digits}f} {unit}".rstrip()

    cpu = cgroup.get("cpu.stat usage_usec")
    anon, cached = (shown(cgroup.get(f"memory.stat {k}"), "MiB", MIB) for k in ("anon", "file"))
    peak_gpu = max(run.gpu_memory) - run.gpu_memory[0] if len(run.gpu_memory) > 1 else None
    rows = [
        ("verdict", "pass" if run.verdict is None else run.verdict, ""),
        *((f"check {k}", f"{v['status']} ({v['detail']})", "") for k, v in checks.items()),
        *((f"device {k}", str(v), "") for k, v in device.items()),
        (
            "time to the result line",
            shown(run.result_seconds, "s", digits=1),
            f"{limits['result_timeout_seconds']} s",
        ),
        (
            "stop time",
            shown(run.stop_seconds, "s", digits=1),
            f"{limits['stop_timeout_seconds']} s",
        ),
        ("exit status", str(run.exit_code), ""),
        ("memory.peak", shown(cgroup.get("memory.peak"), "MiB", MIB), profile["memory_limit"]),
        ("memory at the result line", f"anon {anon}, page cache {cached}", ""),
        ("pids.peak", shown(cgroup.get("pids.peak"), ""), profile["pids_limit"]),
        ("CPU time", shown(cpu, "s", 1e6, 1), f"{profile['cpus']} CPUs"),
        ("GPU memory, peak above the start (sampled)", shown(peak_gpu, "MiB"), ""),
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(2)]
    return "\n".join(
        f"{name:<{widths[0]}}  {value:<{widths[1]}}  {'limit ' + limit if limit else ''}".rstrip()
        for name, value, limit in rows
    )


def _explain(run: Run) -> None:
    """The engine's error and the container's stderr of a failed run, printable text only."""
    if run.start_error:
        print(f"docker start: {run.start_error}", file=sys.stderr)
    text = "".join(c if c.isprintable() or c == "\n" else "?" for c in run.stderr[:4096])
    print(f"stderr of the container:\n{text}", file=sys.stderr)


def no_gpu_run(image: str) -> None:
    run = smoke(image, Selection(None, NO_GPU))
    print(table(run))
    detail = run.result.get("checks", {}).get("cuda_device", {}).get("detail")
    if (run.verdict, detail) != ("cuda_device_failed", "cuda_unavailable"):
        _explain(run)
        raise CheckError(f"verdict {run.verdict!r} (cuda_device: {detail!r}) of a run without GPU")
    if run.exit_code != 0:
        raise CheckError(f"exit status {run.exit_code} after the stop")
    print("ok: without a GPU the reference verdict is cuda_device_failed; graceful stop")


def gpu_run(image: str, *, gpus_all: bool) -> int:
    listed = list_gpus()
    for gpu in listed:
        print(f"nvidia-smi: {gpu.uuid}, {gpu.name}, driver {gpu.driver}")
    selection = select(listed, gpus_all=gpus_all)
    print(f"image {image}, --gpus {selection.gpus}")
    run = smoke(image, selection)
    print(table(run))
    if run.verdict is None:
        return 0
    _explain(run)
    return 1


def _nul(items: list[str]) -> None:
    sys.stdout.write("".join(f"{item}\0" for item in items))


def main(argv: list[str]) -> int:
    command, args = (argv[0], argv[1:]) if argv else ("", [])
    # A terminated check still removes its container and volume (finally in smoke).
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    try:
        if command == "image-config" and len(args) == 1:
            for line in image_config(json.load(sys.stdin), args[0]):
                print(f"ok: {line}")
        elif command == "limit-options" and not args:
            _nul(limit_options())
        elif command == "create-options" and len(args) == 2:
            _nul(create_options(args[0], args[1]))
        elif command == "no-gpu-run" and len(args) == 1:
            no_gpu_run(args[0])
        elif command == "gpu-run" and (len(args) == 1 or args[1:] == ["--gpus-all"]):
            return gpu_run(args[0], gpus_all=len(args) == 2)
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except CheckError as exc:
        print(f"cuda-smoke-check: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
