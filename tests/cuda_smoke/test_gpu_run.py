"""The owner's GPU run (scripts/cuda-smoke-gpu.sh, scripts/cuda_smoke_check.py) from the command
line to the verdict, against a fake engine that keeps containers and volumes: what it asks docker
for, the contracts' reference verdict on what the engine reports, and that only the resources of
the run are removed, whatever fails. Neither docker nor a GPU is used; the output of the container
is that of the real program on the fake GPU of test_program.py.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from tests.conformance.vectors import REPO_ROOT, load
from tests.cuda_smoke.test_check_script import OTHER, UUID, _load
from tests.cuda_smoke.test_program import RUNS, FakeGpu, _run
from tests.diagnostic.test_program import FakeClock

IMAGE_ID = "sha256:" + "7d" * 32
IMAGE = "ghcr.io/alexindacomp/sprut-worker@sha256:" + "5c" * 32
CONTAINER_ID = "c0" * 32
FOREIGN = "a-users-own"
VOLUME = "sprut-diag-" + "ab" * 16
MIB = 2**20

Program = Callable[[list[str]], tuple[bytes, bytes]]


def passing_program(cmd: list[str]) -> tuple[bytes, bytes]:
    """What the image prints on a working GPU: the real program, stopped after its line."""
    _, stdout, stderr, _ = _run(cmd)
    return stdout, stderr


def program_without_gpu(cmd: list[str]) -> tuple[bytes, bytes]:
    _, stdout, stderr, _ = _run(cmd, load=lambda: torch)
    return stdout, stderr


def _hosts_view() -> dict[str, Any]:
    """The HostConfig dockerd reports for the options of the cuda_smoke profile, without the GPU
    request: written out in the Engine API form, null where the engine has null."""
    observed = load(RUNS)["cases"][0]["observed"]["container"]
    return {
        "Privileged": False,
        "Devices": None,
        "PidMode": "",
        "IpcMode": "private",
        "NetworkMode": "none",
        "SecurityOpt": ["no-new-privileges"],
        "CapAdd": None,
        "CapDrop": ["ALL"],
        "ReadonlyRootfs": True,
        "Memory": 4 * 2**30,
        "MemorySwap": 4 * 2**30,
        "NanoCpus": 2_000_000_000,
        "PidsLimit": 256,
        "Ulimits": [
            {"Name": "core", "Hard": 0, "Soft": 0},
            {"Name": "nofile", "Hard": 1024, "Soft": 1024},
        ],
        "LogConfig": {"Type": "json-file", "Config": {"max-file": "1", "max-size": "4m"}},
        "Binds": None,
        "PortBindings": {},
        "Runtime": "runc",
        "UsernsMode": "",
        "VolumesFrom": None,
        "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
        "GroupAdd": None,
        "CgroupParent": "",
        "Cgroup": "",
        "CgroupnsMode": "private",
        "UTSMode": "",
        "DeviceCgroupRules": None,
        "ExtraHosts": None,
        "Dns": [],
        "Links": None,
        "ShmSize": 64 * MIB,
        "Isolation": "",
        "OomKillDisable": False,
        "AutoRemove": False,
        "MaskedPaths": observed["masked_paths"],
        "ReadonlyPaths": observed["readonly_paths"],
    }


class FakeEngine:
    """dockerd and nvidia-smi behind the script's one function that starts a process.

    ``fail`` names the docker command that answers with an error; the container shows its output
    after ``output_after`` polls and exits by itself with ``exits_with`` when that is given.
    """

    def __init__(
        self,
        program: Program = passing_program,
        *,
        gpus: tuple[str, ...] = (UUID,),
        fail: str = "",
        output_after: int = 2,
        exits_with: int | None = None,
        oom: bool = False,
    ) -> None:
        self.program = program
        self.gpus = gpus
        self.fail = fail
        self.output_after = output_after
        self.exits_with = exits_with
        self.oom = oom
        self.containers: dict[str, dict[str, Any]] = {FOREIGN: {}}
        self.volumes = {FOREIGN}
        self.docker_calls: list[tuple[str, ...]] = []
        self.created: list[str] = []  # the docker create arguments
        self.polls = 0

    def __call__(self, *argv: str, timeout: float = 120) -> subprocess.CompletedProcess[bytes]:
        del timeout
        if argv[0] == "nvidia-smi":
            return self._nvidia_smi(argv)
        assert argv[0] == "docker"
        self.docker_calls.append(argv)
        words = 2 if argv[1] in ("container", "image", "volume") else 1
        command, args = " ".join(argv[1 : 1 + words]), list(argv[1 + words :])
        if command == self.fail:
            return subprocess.CompletedProcess(argv, 1, b"", b"error from the daemon")
        code, stdout, stderr = getattr(self, "_" + command.replace(" ", "_"))(args)
        return subprocess.CompletedProcess(argv, code, stdout, stderr)

    def _nvidia_smi(self, argv: tuple[str, ...]) -> subprocess.CompletedProcess[bytes]:
        if self.fail == "nvidia-smi":
            return subprocess.CompletedProcess(argv, 9, b"", b"no driver")
        query = argv[1].removeprefix("--query-gpu=").split(",")
        used = 100 if self.polls == 0 else 400
        facts = {"name": "RTX", "driver_version": "580.1", "memory.used": str(used)}
        rows = [", ".join({**facts, "uuid": u}[key] for key in query) for u in self.gpus]
        return subprocess.CompletedProcess(argv, 0, "".join(r + "\n" for r in rows).encode(), b"")

    def _image_inspect(self, args: list[str]) -> tuple[int, bytes, bytes]:
        assert args == [IMAGE]
        return 0, json.dumps([{"Id": IMAGE_ID, "Config": self._image_config()}]).encode(), b""

    @staticmethod
    def _image_config() -> dict[str, Any]:
        return {
            "Entrypoint": ["/usr/local/bin/python3", "-I", "-m", "sprut_worker.cuda_smoke"],
            "WorkingDir": "/",
            "Env": ["PATH=/usr/local/bin:/usr/bin"],
            "Labels": {"org.opencontainers.image.title": "sprut-worker-cuda-smoke"},
        }

    def _volume_inspect(self, args: list[str]) -> tuple[int, bytes, bytes]:
        return (0, b"[{}]", b"") if args[0] in self.volumes else (1, b"[]", b"no such volume")

    def _volume_create(self, args: list[str]) -> tuple[int, bytes, bytes]:
        self.volumes.add(args[-1])
        return 0, args[-1].encode() + b"\n", b""

    def _volume_rm(self, args: list[str]) -> tuple[int, bytes, bytes]:
        for name in args:
            assert not any(c.get("volume") == name for c in self.containers.values()), "in use"
            self.volumes.remove(name)
        return 0, b"", b""

    def _create(self, args: list[str]) -> tuple[int, bytes, bytes]:
        self.created = args
        at = args.index(IMAGE_ID)  # by id, never by a name that could move
        options, cmd = args[:at], args[at + 1 :]

        def values(name: str) -> list[str]:
            return [options[i + 1] for i, option in enumerate(options) if option == name]

        mount = dict(part.split("=", 1) for part in values("--mount")[0].split(","))
        requests = [
            {
                "Driver": "",
                "Count": -1 if gpus == "all" else 0,
                "DeviceIDs": None if gpus == "all" else gpus.removeprefix("device=").split(","),
                "Capabilities": [["gpu"]],
                "Options": None,
            }
            for gpus in values("--gpus")
        ]
        config = self._image_config()
        labels = dict(label.split("=", 1) for label in values("--label"))
        self.containers[CONTAINER_ID] = {
            "volume": mount["source"],
            "state": {"Running": False, "Pid": 0, "ExitCode": 0, "OOMKilled": False},
            "output": (b"", b""),
            "cmd": cmd,
            "inspect": {
                "Image": IMAGE_ID,
                "Name": "/" + values("--name")[0],
                "Mounts": [
                    {
                        "Type": "volume",
                        "Name": mount["source"],
                        "Driver": "local",
                        "RW": True,
                        "Destination": mount["target"],
                    }
                ],
                "HostConfig": {**_hosts_view(), "DeviceRequests": requests or None},
                "Config": {
                    **config,
                    "User": "65532:65532",
                    "StopSignal": "SIGTERM",
                    "Tty": False,
                    "OpenStdin": False,
                    "Labels": {**config["Labels"], **labels},
                    "Cmd": cmd,
                },
            },
        }
        return 0, CONTAINER_ID.encode() + b"\n", b""

    def _container_inspect(self, args: list[str]) -> tuple[int, bytes, bytes]:
        container = self.containers[args[0]]
        document = {**container["inspect"], "State": container["state"]}
        return 0, json.dumps([document]).encode(), b""

    def _start(self, args: list[str]) -> tuple[int, bytes, bytes]:
        # Pid stays 0: /proc/0 does not exist, so the cgroup is read through docker exec.
        self.containers[args[0]]["state"]["Running"] = True
        return 0, b"", b""

    def _logs(self, args: list[str]) -> tuple[int, bytes, bytes]:
        container = self.containers[args[0]]
        self.polls += 1
        if self.polls == self.output_after:
            container["output"] = self.program(container["cmd"])
            if self.exits_with is not None:
                self._exit(container, self.exits_with)
        return 0, *container["output"]

    def _exit(self, container: dict[str, Any], code: int) -> None:
        container["state"].update(Running=False, ExitCode=code, OOMKilled=self.oom)

    def _exec(self, args: list[str]) -> tuple[int, bytes, bytes]:
        if not self.containers[args[0]]["state"]["Running"]:
            return 1, b"", b"container is not running"
        files = {
            "pids.peak": "41\n",
            "memory.peak": f"{1500 * MIB}\n",
            "memory.stat": f"anon {900 * MIB}\nfile {600 * MIB}\n",
            "cpu.stat": "usage_usec 9500000\n",
        }
        assert args[1] == "cat"
        return 0, files[Path(args[2]).name].encode(), b""

    def _stop(self, args: list[str]) -> tuple[int, bytes, bytes]:
        assert args[:2] == ["-t", "10"]
        self._exit(self.containers[args[2]], 0)
        return 0, b"", b""

    def _rm(self, args: list[str]) -> tuple[int, bytes, bytes]:
        del self.containers[args[-1]]
        return 0, b"", b""

    def only_foreign_left(self) -> bool:
        return set(self.containers) == {FOREIGN} and self.volumes == {FOREIGN}


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """The script on a fake clock; main() installs a SIGTERM handler, which is put back."""
    module = _load("cuda_smoke_check_engine", REPO_ROOT / "scripts" / "cuda_smoke_check.py")
    clock = FakeClock()
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, sleep=clock.sleep))
    monkeypatch.setattr(module, "clock", clock, raising=False)
    before = signal.getsignal(signal.SIGTERM)
    yield module
    signal.signal(signal.SIGTERM, before)


@pytest.mark.parametrize(
    ("flags", "gpus", "requested"),
    [
        pytest.param([], (UUID,), f"device={UUID}", id="linux"),
        pytest.param([], (UUID, OTHER), f"device={UUID}", id="linux-first-of-two"),
        pytest.param(["--gpus-all"], (UUID,), "all", id="wsl2"),
    ],
)
def test_a_gpu_run_of_the_program_passes_and_reports_its_measurements(
    check: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    gpus: tuple[str, ...],
    requested: str,
) -> None:
    engine = FakeEngine(gpus=gpus)
    monkeypatch.setattr(check, "_command", engine)

    code = check.main(["gpu-run", IMAGE, *flags])

    out, err = capsys.readouterr()
    rows = {line.split("  ")[0]: line.split() for line in out.splitlines()}
    assert (code, err) == (0, "")
    assert rows["verdict"] == ["verdict", "pass"]
    assert rows["device uuid"][-1] == UUID
    assert rows["memory.peak"][1:3] == ["1500", "MiB"]
    assert rows["pids.peak"][1] == "41"
    assert "300 MiB" in out  # GPU memory above what was in use before the start
    # Exactly the options of the profile with this GPU request, then the image by id and the run.
    at = engine.created.index(IMAGE_ID)
    volume = engine.created[engine.created.index("--name") + 1].removesuffix("-cuda")
    assert engine.created[:at] == check.create_options(volume, requested)
    assert engine.created[at + 1] == "cuda"
    assert len(engine.created) == at + 3
    assert engine.only_foreign_left()


def test_every_run_has_its_own_nonce_volume_and_name(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[tuple[str, str, str]] = []
    for _ in range(2):
        engine = FakeEngine()
        monkeypatch.setattr(check, "_command", engine)
        assert check.gpu_run(IMAGE, gpus_all=False) == 0
        mount, name = (engine.created[engine.created.index(o) + 1] for o in ("--mount", "--name"))
        created.append((engine.created[-1], mount, name))

    for first, second in zip(*created, strict=True):
        assert first != second


@pytest.mark.parametrize(
    ("flags", "gpus", "fail", "reason"),
    [
        pytest.param([], (), "", "no GPU", id="none-listed"),
        pytest.param(["--gpus-all"], (), "", "no GPU", id="wsl2-none-listed"),
        pytest.param(
            ["--gpus-all"], (UUID, OTHER), "", "gpu_selection_unsupported", id="wsl2-two-listed"
        ),
        pytest.param([], (UUID,), "nvidia-smi", "no driver", id="nvidia-smi-fails"),
    ],
)
def test_a_gpu_that_cannot_be_chosen_is_refused_before_docker_is_asked_for_anything(
    check: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    gpus: tuple[str, ...],
    fail: str,
    reason: str,
) -> None:
    engine = FakeEngine(gpus=gpus, fail=fail)
    monkeypatch.setattr(check, "_command", engine)

    code = check.main(["gpu-run", IMAGE, *flags])

    assert code == 1
    assert reason in capsys.readouterr().err
    assert engine.docker_calls == []


@pytest.mark.parametrize(
    ("engine", "verdict", "elapsed"),
    [
        pytest.param(
            lambda: FakeEngine(output_after=10**9), "result_missing", 180, id="no-line-in-time"
        ),
        pytest.param(
            lambda: FakeEngine(lambda cmd: (b"", b"Fatal Python error"), exits_with=139),
            "result_missing",
            1,
            id="crashed",
        ),
        pytest.param(
            lambda: FakeEngine(lambda cmd: (b"", b""), exits_with=137, oom=True),
            "oom_killed",
            1,
            id="out-of-memory",
        ),
        pytest.param(lambda: FakeEngine(exits_with=0), "exited_early", 1, id="did-not-wait"),
        pytest.param(
            lambda: FakeEngine(
                lambda cmd: _run(cmd, load=lambda: FakeGpu(uuid=OTHER.removeprefix("GPU-")))[1:3]
            ),
            "device_mismatch",
            1,
            id="another-gpu",
        ),
        pytest.param(
            lambda: FakeEngine(program_without_gpu), "cuda_device_failed", 1, id="no-gpu-inside"
        ),
        pytest.param(lambda: FakeEngine(fail="start"), "gpu_start_refused", 1, id="no-toolkit"),
    ],
)
def test_a_failed_gpu_run_exits_1_with_the_reference_verdict(
    check: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine: Callable[[], FakeEngine],
    verdict: str,
    elapsed: float,
) -> None:
    fake = engine()
    monkeypatch.setattr(check, "_command", fake)
    start = check.clock.now

    code = check.main(["gpu-run", IMAGE])

    assert code == 1
    assert f"verdict {verdict}" in " ".join(capsys.readouterr().out.split())
    assert check.clock.now - start == pytest.approx(elapsed, abs=1)
    assert fake.only_foreign_left()


@pytest.mark.parametrize(
    "fail", ["image inspect", "volume create", "create", "container inspect", "start", "stop"]
)
def test_a_docker_command_that_fails_leaves_nothing_of_the_run(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, fail: str
) -> None:
    engine = FakeEngine(fail=fail)
    monkeypatch.setattr(check, "_command", engine)

    code = check.main(["gpu-run", IMAGE])

    assert code == 1
    assert engine.only_foreign_left()


@pytest.mark.parametrize("interrupt", ["terminated", "ctrl-c"])
def test_an_interrupted_wait_leaves_nothing_of_the_run(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, interrupt: str
) -> None:
    engine = FakeEngine(output_after=10**9)
    monkeypatch.setattr(check, "_command", engine)

    def during_the_wait(count: int) -> None:
        if count == 3:
            assert not engine.only_foreign_left()
            if interrupt == "ctrl-c":
                raise KeyboardInterrupt
            signal.raise_signal(signal.SIGTERM)

    check.clock.on_sleep = during_the_wait

    with pytest.raises(KeyboardInterrupt if interrupt == "ctrl-c" else SystemExit):
        check.main(["gpu-run", IMAGE])

    assert engine.only_foreign_left()


def test_a_volume_that_exists_already_is_not_used_and_not_removed(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    engine.volumes.add(VOLUME)
    monkeypatch.setattr(check, "_command", engine)
    monkeypatch.setattr(check, "secrets", SimpleNamespace(token_hex=lambda size: "ab" * size))

    code = check.main(["gpu-run", IMAGE])

    assert code == 1
    assert engine.volumes == {FOREIGN, VOLUME}
    assert engine.created == []


def test_the_image_check_without_a_gpu_expects_the_missing_device(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = FakeEngine(program_without_gpu, gpus=())
    monkeypatch.setattr(check, "_command", engine)

    assert check.main(["no-gpu-run", IMAGE]) == 0
    assert "cuda_device_failed" in capsys.readouterr().out
    assert "--gpus" not in engine.created
    assert engine.only_foreign_left()

    # An image that reports a GPU nobody gave it does not pass.
    engine = FakeEngine(passing_program, gpus=())
    monkeypatch.setattr(check, "_command", engine)

    assert check.main(["no-gpu-run", IMAGE]) == 1
    assert engine.only_foreign_left()


# scripts/cuda-smoke-gpu.sh with stub programs first in PATH.


@pytest.fixture
def script(tmp_path: Path) -> Callable[..., tuple[int, str, list[str]]]:
    """Runs the shell script; gives its status, its stderr and the stubs that were called."""
    stubs = tmp_path / "заглушки docker"
    stubs.mkdir()
    called = stubs / "called"
    called.touch()
    listed = f"{UUID}, a, 580.1\\n{OTHER}, b, 580.1\\n"
    for name, answer in (("docker", "exit 1"), ("nvidia-smi", f"printf '{listed}'")):
        stub = stubs / name
        stub.write_text(
            f'#!/bin/sh\necho {name} >>"$(dirname "$0")/called"\n{answer}\n', encoding="utf-8"
        )
        stub.chmod(0o755)

    def run(*args: str) -> tuple[int, str, list[str]]:
        done = subprocess.run(  # noqa: S603
            [str(REPO_ROOT / "scripts" / "cuda-smoke-gpu.sh"), *args],
            env={"PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}"},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return done.returncode, done.stderr, called.read_text(encoding="utf-8").split()

    return run


@pytest.mark.parametrize(
    "args",
    [(), ("--gpus-all",), ("image", "--gpus"), ("image", "--gpus-all", "x"), ("--help",)],
    ids=" ".join,
)
def test_the_owner_script_refuses_other_arguments_without_running_anything(
    script: Callable[..., tuple[int, str, list[str]]], args: tuple[str, ...]
) -> None:
    code, stderr, called = script(*args)

    assert code == 2
    assert stderr.startswith("usage: ")
    assert called == []


def test_the_owner_script_passes_the_wsl2_flag_on(
    script: Callable[..., tuple[int, str, list[str]]],
) -> None:
    # Two GPUs are listed: only --gpus-all refuses that, and before docker is called.
    code, stderr, called = script("image", "--gpus-all")

    assert (code, called) == (1, ["nvidia-smi"])
    assert "gpu_selection_unsupported" in stderr
