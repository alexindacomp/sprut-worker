"""scripts/cuda_smoke_check.py (the image check and the owner's GPU run) without docker or a GPU:
the options it builds, the GPU it selects and what it reports."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.conformance.vectors import CONTRACTS_DIR, REPO_ROOT, load

UUID = "GPU-1a2b3c4d-5e6f-4a1b-9c2d-3e4f5a6b7c8d"
OTHER = "GPU-ffffffff-5e6f-4a1b-9c2d-3e4f5a6b7c8d"
VOLUME = "sprut-diag-89abcdef0123456789abcdef01234567"
NONCE = "c0ffee00" * 8


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, name, module)  # dataclasses look it up
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def check() -> ModuleType:
    return _load("cuda_smoke_check", REPO_ROOT / "scripts" / "cuda_smoke_check.py")


@pytest.fixture(scope="module")
def conforms() -> Any:
    """The contracts' reference: whether docker options conform to a run profile."""
    reference = _load("sprut_contracts_validate_options", CONTRACTS_DIR / "tools" / "validate.py")
    profiles = json.loads(
        (CONTRACTS_DIR / "registry" / "run-profiles.json").read_text(encoding="utf-8")
    )
    return lambda options: reference.run_conforms(profiles, "cuda_smoke", options, ["cuda", NONCE])


@pytest.mark.parametrize("gpus", [f"device={UUID}", "all"])
def test_the_options_of_a_gpu_run_conform_to_the_profile(
    check: ModuleType, conforms: Any, gpus: str
) -> None:
    options = check.create_options(VOLUME, gpus)

    assert conforms(options)
    assert options[options.index("--gpus") + 1] == gpus


def test_a_run_without_a_gpu_differs_only_in_the_gpus_option(check: ModuleType) -> None:
    with_gpu = check.create_options(VOLUME, f"device={UUID}")
    at = with_gpu.index("--gpus")

    assert check.create_options(VOLUME, None) == with_gpu[:at] + with_gpu[at + 2 :]


def test_the_check_commands_run_under_every_limit_of_the_profile(check: ModuleType) -> None:
    options = check.limit_options()

    assert not {"--gpus", "--mount", "--name"} & set(options)
    full = check.create_options(VOLUME, f"device={UUID}")
    for name in ("--gpus", "--mount", "--name"):
        at = full.index(name)
        del full[at : at + 2]
    assert options == full


@pytest.mark.parametrize("gpus", ["0", "device=0", "device=MIG-1", f"device={UUID},{OTHER}", ""])
def test_any_other_gpu_selection_is_refused(check: ModuleType, gpus: str) -> None:
    with pytest.raises(check.CheckError):
        check.create_options(VOLUME, gpus)


def test_linux_takes_the_first_listed_gpu_by_uuid(check: ModuleType) -> None:
    listed = [check.Gpu(UUID, "a", "580.1"), check.Gpu(OTHER, "b", "580.1")]

    selection = check.select(listed, gpus_all=False)

    assert (selection.gpus, selection.uuid, selection.platform) == (f"device={UUID}", UUID, "linux")


def test_all_gpus_only_while_exactly_one_is_listed(check: ModuleType) -> None:
    one = check.Gpu(UUID, "a", "580.1")

    selection = check.select([one], gpus_all=True)

    assert (selection.gpus, selection.uuid, selection.listed) == ("all", UUID, 1)
    assert selection.platform == "windows_wsl2"
    for listed in ([], [one, check.Gpu(OTHER, "b", "580.1")]):
        with pytest.raises(check.CheckError):
            check.select(listed, gpus_all=True)


def test_the_gpu_request_of_the_engine_is_judged_as_in_the_vectors(check: ModuleType) -> None:
    # The Engine API form of docs/diagnostic-protocol.md section 7.2 items 1 (Linux and WSL2).
    vectors = {c["name"]: c for c in load("cuda-smoke-runs/cases.json")["cases"]}
    for name, request in (
        ("cuda-pass", {"Count": 0, "DeviceIDs": [UUID]}),
        ("wsl2-all-pass", {"Count": -1, "DeviceIDs": None}),
    ):
        inspect = {
            "Image": "sha256:0",
            "Name": "/x",
            "Config": {},
            "HostConfig": {
                "DeviceRequests": [
                    {"Driver": "", "Capabilities": [["gpu"]], "Options": None, **request}
                ]
            },
        }
        observed = check.shared.observed_container(inspect)["device_requests"]
        assert observed == vectors[name]["observed"]["container"]["device_requests"], name


def _image_inspect(check: ModuleType, **changed: Any) -> list[dict[str, Any]]:
    """docker image inspect of the image as it should be, with members of Config changed."""
    spec = check.IMAGE
    labels = {
        "org.opencontainers.image.title": spec.title,
        "org.opencontainers.image.source": check.shared.SOURCE,
        "org.opencontainers.image.version": "1.2.3",
        spec.protocol_label: "1",
    }
    config = {
        "User": "65532:65532",
        "Entrypoint": spec.entrypoint,
        "WorkingDir": "/",
        "Env": ["PATH=/usr/bin"],
        "Labels": labels,
    }
    return [{"Os": "linux", "Architecture": "amd64", "Config": config | changed}]


def test_the_config_of_the_image_as_built_is_accepted(check: ModuleType) -> None:
    assert check.image_config(_image_inspect(check), "1.2.3")
    empty = {"Volumes": None, "Healthcheck": None, "Cmd": None}
    assert check.image_config(_image_inspect(check, **empty), "1.2.3")


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        *(
            pytest.param({"Env": ["PATH=/usr/bin", env]}, "NVIDIA_", id=env.partition("=")[0])
            for env in (
                "NVIDIA_VISIBLE_DEVICES=all",
                "NVIDIA_DRIVER_CAPABILITIES=all",
                "NVIDIA_REQUIRE_CUDA=cuda>=13.0",
                "NVIDIA_DISABLE_REQUIRE=",
            )
        ),
        pytest.param({"Volumes": {"/sprut/state": {}}}, "volumes", id="volume"),
        pytest.param(
            {"Healthcheck": {"Test": ["CMD", "/bin/true"]}}, "HEALTHCHECK", id="healthcheck"
        ),
        pytest.param({"User": "0:0"}, "User", id="root"),
        pytest.param({"Cmd": ["cuda"]}, "CMD", id="cmd"),
        pytest.param(
            {"Entrypoint": ["/bin/sh", "-c", "python3 -m sprut_worker.cuda_smoke"]},
            "Entrypoint",
            id="shell-entrypoint",
        ),
        pytest.param(
            {
                "Entrypoint": [
                    "/usr/local/bin/python3",
                    "-I",
                    "-m",
                    "sprut_worker.diagnostic",
                ]
            },
            "Entrypoint",
            id="diagnostic-entrypoint",
        ),
    ],
)
def test_an_image_config_the_run_does_not_allow_is_refused(
    check: ModuleType, changed: dict[str, Any], reason: str
) -> None:
    with pytest.raises(check.CheckError, match=reason):
        check.image_config(_image_inspect(check, **changed), "1.2.3")


class FakeDocker:
    """docker and nvidia-smi as the script calls them; the container never starts."""

    def __init__(self, *, fail: str = "") -> None:
        self.calls: list[tuple[str, ...]] = []
        self.fail = fail

    def __call__(self, *argv: str, timeout: float = 120) -> subprocess.CompletedProcess[bytes]:
        del timeout
        self.calls.append(argv)
        code, stdout, stderr = 0, b"", b""
        if argv[0] == "nvidia-smi":
            stdout = f"{UUID}, 100\n".encode()
        elif argv[1:3] == ("volume", "inspect"):
            code = 1
        elif argv[1] == "create":
            stdout = b"container-id\n"
        elif argv[1:3] == ("image", "inspect"):
            stdout = json.dumps([{"Id": "sha256:1", "Config": {}}]).encode()
        elif argv[1:3] == ("container", "inspect"):
            state = {"Running": False, "Pid": 0, "ExitCode": 128, "OOMKilled": False}
            document = {"State": state, "Image": "sha256:1", "Name": "/x"}
            stdout = json.dumps([{**document, "Config": {}, "HostConfig": {}}]).encode()
        elif argv[1] == "start":
            code, stderr = 1, b"could not select device driver"
        if argv[1] == self.fail:
            code, stderr = 1, b"broken"
        return subprocess.CompletedProcess(argv, code, stdout, stderr)


@pytest.mark.parametrize("fail", ["", "logs", "create"])
def test_a_run_removes_exactly_what_it_created(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, fail: str
) -> None:
    docker = FakeDocker(fail=fail)
    monkeypatch.setattr(check, "_command", docker)
    cases: list[dict[str, Any]] = []

    def verdict(protocol: object, case: dict[str, Any]) -> str:
        del protocol
        cases.append(case)
        return "gpu_start_refused"

    monkeypatch.setattr(check, "_reference_verdict", verdict)
    selection = check.Selection(f"device={UUID}", UUID)

    if fail == "create":
        with pytest.raises(check.CheckError, match="broken"):
            check.smoke("image", selection)
    else:
        run = check.smoke("image", selection)
        assert run.verdict == "gpu_start_refused"
        assert "device driver" in run.start_error
        assert cases[0]["observed"]["start_refused"] is True
        assert cases[0]["recorded"]["gpu_device"] == UUID

    volume = next(c[-1] for c in docker.calls if c[1:3] == ("volume", "create"))
    removed = [c for c in docker.calls if "rm" in c]
    expected: list[tuple[str, ...]] = [("docker", "volume", "rm", volume)]
    if fail != "create":
        expected.insert(0, ("docker", "rm", "-f", "-v", "container-id"))
    assert removed == expected


def test_the_table_of_a_run_that_showed_nothing(check: ModuleType) -> None:
    lines = check.table(check.Run(verdict="gpu_start_refused")).splitlines()

    assert lines[0].split() == ["verdict", "gpu_start_refused"]
    assert any(line.startswith("memory.peak") and line.endswith("limit 4g") for line in lines)


def test_the_table_of_a_measured_run(check: ModuleType) -> None:
    result = json.loads(load("cuda-smoke-runs/cases.json")["cases"][0]["observed"]["stdout"])
    run = check.Run(
        result=result,
        result_seconds=12.34,
        stop_seconds=0.21,
        exit_code=0,
        cgroup={"memory.peak": 1500 * 2**20, "pids.peak": 41, "cpu.stat usage_usec": 9_500_000},
        gpu_memory=[100, 420, 390],
    )

    rows = {line.split("  ")[0]: line for line in check.table(run).splitlines()}

    assert rows["verdict"].split() == ["verdict", "pass"]
    assert UUID in rows["device uuid"]
    for name, value, limit in (
        ("time to the result line", "12.3 s", "limit 180 s"),
        ("stop time", "0.2 s", "limit 10 s"),
        ("memory.peak", "1500 MiB", "limit 4g"),
        ("pids.peak", "41", "limit 256"),
        ("CPU time", "9.5 s", "limit 2 CPUs"),
        ("GPU memory, peak above the start (sampled)", "320 MiB", ""),
    ):
        assert value in rows[name]
        assert rows[name].endswith(limit)
