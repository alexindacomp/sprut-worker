#!/usr/bin/env python3
"""Helper of scripts/check-diagnostic-image.sh: everything it takes from the pinned contracts.

scripts/cuda_smoke_check.py loads it for what both images share (ImageSpec, expand_options,
image_config, observed_image, observed_container, labels, volume_options).

Standard library only; runs on the host (python3 -I), never inside the image it checks. The
options, names, labels and limits come from contracts/registry (run-profiles.json, profile
``diagnostic``; diagnostic-protocol.json; ownership.json), so a change there that the image or
this check no longer meets fails the check instead of drifting. The verdict on a real run is the
reference of the contracts (tools/validate.py ``diagnostic_run_verdict``): the same rules a client
applies (docs/diagnostic-protocol.md sections 2.1 and 5), on what the engine reports.

Subcommands (output NUL-separated where it is a list of arguments):
  random-hex <bytes>                     lowercase hex from the OS random source
  volume-options                         docker volume create options (driver, labels)
  create-options <volume> <mode>         docker create options of the diagnostic profile
  image-config <version>                 checks the image inspect (JSON on stdin)
  verdict <mode> <nonce> <volume> <dir>  the reference verdict of one run recorded in <dir>
"""

from __future__ import annotations

import importlib.util
import json
import re
import secrets
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"

WORKING_DIR = "/"
PLATFORM = ("linux", "amd64")
SOURCE = "https://github.com/alexindacomp/sprut-worker"
# The ownership label "profile" of the throwaway check resources: not a client profile name.
CHECK_PROFILE = "sprut-worker-check"


@dataclass(frozen=True)
class ImageSpec:
    """What the config of one of the two smoke images must hold."""

    protocol: str  # its file in contracts/registry
    module: str
    title: str
    protocol_label: str

    @property
    def entrypoint(self) -> list[str]:
        return ["/usr/local/bin/python3", "-I", "-m", self.module]


# The diagnostic image (Dockerfile target diagnostic).
DIAGNOSTIC = ImageSpec(
    protocol="registry/diagnostic-protocol.json",
    module="sprut_worker.diagnostic",
    title="sprut-worker-diagnostic",
    protocol_label="io.github.alexindacomp.sprut-worker.diagnostic.protocol-version",
)


class CheckError(Exception):
    """The image or a run does not conform."""


def _json(relative: str) -> Any:
    return json.loads((CONTRACTS / relative).read_text(encoding="utf-8"))


def run_profile(profile_id: str) -> dict[str, Any]:
    profiles = _json("registry/run-profiles.json")["profiles"]
    profile = next((p for p in profiles if p["id"] == profile_id), None)
    if not isinstance(profile, dict):
        raise CheckError(f"registry/run-profiles.json has no {profile_id} profile")
    return profile


def _parameters() -> dict[str, str]:
    return {p["name"]: p["pattern"] for p in _json("registry/run-profiles.json")["parameters"]}


def _protocol() -> dict[str, Any]:
    data: dict[str, Any] = _json(DIAGNOSTIC.protocol)
    return data


def _ownership() -> dict[str, Any]:
    data: dict[str, Any] = _json("registry/ownership.json")
    return data


def _reference() -> ModuleType:
    path = CONTRACTS / "tools" / "validate.py"
    spec = importlib.util.spec_from_file_location("sprut_contracts_validate", path)
    if spec is None or spec.loader is None:
        raise CheckError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _matches(pattern: str, value: str, what: str) -> str:
    # The registry patterns are anchored with ^...$; fullmatch also refuses a trailing LF.
    if not re.fullmatch(pattern.removeprefix("^").removesuffix("$"), value):
        raise CheckError(f"{what} {value!r} does not match {pattern!r}")
    return value


def labels() -> dict[str, str]:
    """The required ownership labels (registry/ownership.json) of the check's resources."""
    out: dict[str, str] = {}
    for label in _ownership()["labels"]:
        if not label["required"]:
            continue
        value = CHECK_PROFILE if label["name"] == "profile" else label.get("value")
        if not isinstance(value, str):
            raise CheckError(f"no value for the required label {label['key']}")
        out[label["key"]] = _matches(label["value_pattern"], value, label["key"])
    return out


def volume_options() -> list[str]:
    options = ["--driver", _protocol()["state"]["volume_driver"]]
    for key, value in labels().items():
        options += ["--label", f"{key}={value}"]
    return options


def create_options(volume: str, mode: str) -> list[str]:
    """``docker create`` options of the diagnostic profile for one run."""
    state = _protocol()["state"]
    _matches(state["volume_name_pattern"], volume, "volume name")
    name = _matches(state["container_name_pattern"], f"{volume}-{mode}", "container name")
    mount = f"type=volume,source={volume},target={state['mount_target']}"
    return expand_options(run_profile("diagnostic"), {"state_mount": mount, "container_name": name})


def expand_options(profile: dict[str, Any], parameters: Mapping[str, str]) -> list[str]:
    """``docker create`` options: every docker_run_options group of the profile with its limits and
    run parameters substituted, then the labels of other_options (--detach is docker run only,
    docs/diagnostic-protocol.md section 2)."""
    patterns = _parameters()
    values = {**profile["limits"], **parameters}
    options: list[str] = []
    for group in profile["docker_run_options"]:
        for token in group:
            placeholder = re.fullmatch(r"\{([a-z_]+)\}", token)
            if placeholder is None:
                options.append(token)
                continue
            key = placeholder.group(1)
            if key not in values:
                raise CheckError(f"no value for {token} of the {profile['id']} profile")
            options.append(_matches(patterns[key], values[key], key))
    for group in profile["other_options"]:
        if group == ["--detach"]:
            continue
        if group != ["--label", "{label}"]:
            raise CheckError(f"unexpected other_options group {group}")
        for key, value in labels().items():
            options += ["--label", _matches(patterns["label"], f"{key}={value}", "label")]
    return options


def image_config(inspect: Any, version: str, spec: ImageSpec = DIAGNOSTIC) -> list[str]:
    """Section 2.1 rule 1 and section 4 on ``docker image inspect``; returns what was checked."""
    if not isinstance(inspect, list) or len(inspect) != 1:
        raise CheckError("expected the inspect of exactly one image")
    image = inspect[0]
    config = image.get("Config") or {}
    proto, namespace = _json(spec.protocol), _ownership()["label_namespace"] + "."
    found = []
    if config.get("User") != proto["image_user"]:
        raise CheckError(f"User is {config.get('User')!r}, expected {proto['image_user']!r}")
    found.append(f"user {proto['image_user']}")
    if config.get("Volumes"):
        raise CheckError(f"the image declares volumes {sorted(config['Volumes'])}")
    if config.get("Healthcheck") is not None:
        raise CheckError("the image declares a HEALTHCHECK")
    found.append("no VOLUME, no HEALTHCHECK")
    entrypoint = config.get("Entrypoint")
    if entrypoint != spec.entrypoint:
        raise CheckError(f"Entrypoint is {entrypoint!r}, expected {spec.entrypoint!r}")
    if config.get("Cmd"):
        raise CheckError(f"the image has a CMD {config['Cmd']!r}")
    found.append(f"exec-form ENTRYPOINT {spec.entrypoint}, no CMD")
    if config.get("WorkingDir") != WORKING_DIR:
        raise CheckError(f"WorkingDir is {config.get('WorkingDir')!r}, expected {WORKING_DIR!r}")
    env = config.get("Env") or []
    if not any(isinstance(e, str) and e.startswith("PATH=/") for e in env):
        raise CheckError("Config.Env declares no PATH")
    found.append("WorkingDir /, Env declares PATH")
    image_labels = config.get("Labels") or {}
    sprut = sorted(k for k in image_labels if k.startswith(namespace))
    if sprut:
        raise CheckError(f"labels in the Sprut namespace {namespace}: {sprut}")
    expected = {
        "org.opencontainers.image.title": spec.title,
        "org.opencontainers.image.source": SOURCE,
        "org.opencontainers.image.version": version,
        spec.protocol_label: str(proto["protocol_version"]),
    }
    for key, value in expected.items():
        if image_labels.get(key) != value:
            raise CheckError(f"label {key} is {image_labels.get(key)!r}, expected {value!r}")
    found.append(f"labels title/source/version {version}/protocol {proto['protocol_version']}")
    platform = (image.get("Os"), image.get("Architecture"))
    if platform != PLATFORM:
        raise CheckError(f"platform {platform}, expected {PLATFORM}")
    found.append("platform linux/amd64")
    return found


def _list(value: Any) -> Any:
    return [] if value is None else value


def _map(value: Any) -> Any:
    return {} if value is None else value


def observed_image(image: dict[str, Any]) -> dict[str, Any]:
    config = image.get("Config") or {}
    health = config.get("Healthcheck")
    return {
        "id": image["Id"],
        "volumes": sorted(_map(config.get("Volumes"))),
        "healthcheck": health is not None and health.get("Test") != ["NONE"],
        "entrypoint": _list(config.get("Entrypoint")),
        "working_dir": config.get("WorkingDir", ""),
        "env": _list(config.get("Env")),
        "labels": _map(config.get("Labels")),
    }


def observed_container(c: dict[str, Any]) -> dict[str, Any]:
    """The container inspect in the vectors' form (INSPECT_MEMBERS of tools/validate.py); a null
    list or map counts as empty (section 2.1 rule 2), a null PidsLimit or Ulimits stays unset."""
    h, cfg = c["HostConfig"], c["Config"]
    log = h.get("LogConfig") or {}
    log_config = log.get("Config") or {}
    restart = h.get("RestartPolicy") or {}
    ulimits = h.get("Ulimits")
    return {
        "image": c["Image"],
        "name": c["Name"][1:] if c["Name"].startswith("/") else c["Name"],
        "mounts": [
            {
                "type": m.get("Type"),
                "name": m.get("Name"),
                "driver": m.get("Driver"),
                "rw": m.get("RW"),
                "destination": m.get("Destination"),
            }
            for m in _list(c.get("Mounts"))
        ],
        "privileged": h.get("Privileged"),
        "devices": _list(h.get("Devices")),
        "pid_mode": h.get("PidMode"),
        "ipc_mode": h.get("IpcMode"),
        "network_mode": h.get("NetworkMode"),
        "security_opt": _list(h.get("SecurityOpt")),
        "cap_add": _list(h.get("CapAdd")),
        "cap_drop": _list(h.get("CapDrop")),
        "readonly_rootfs": h.get("ReadonlyRootfs"),
        "user": cfg.get("User"),
        "memory": h.get("Memory"),
        "memory_swap": h.get("MemorySwap"),
        "nano_cpus": h.get("NanoCpus"),
        "pids_limit": h.get("PidsLimit"),
        "ulimits": None
        if ulimits is None
        else [{"name": u["Name"], "soft": u["Soft"], "hard": u["Hard"]} for u in ulimits],
        "stop_signal": cfg.get("StopSignal"),
        "log_type": log.get("Type"),
        "log_max_size": log_config.get("max-size"),
        "log_max_file": log_config.get("max-file"),
        "tty": cfg.get("Tty"),
        "open_stdin": cfg.get("OpenStdin"),
        "binds": _list(h.get("Binds")),
        "tmpfs": _map(h.get("Tmpfs")),
        "port_bindings": _map(h.get("PortBindings")),
        "runtime": h.get("Runtime"),
        "userns_mode": h.get("UsernsMode"),
        "device_requests": [
            {
                "driver": r.get("Driver"),
                "count": r.get("Count"),
                "device_ids": r.get("DeviceIDs"),
                "capabilities": r.get("Capabilities"),
                "options": r.get("Options"),
            }
            for r in _list(h.get("DeviceRequests"))
        ],
        "volumes_from": _list(h.get("VolumesFrom")),
        "sysctls": _map(h.get("Sysctls")),
        "restart_policy": {
            "name": restart.get("Name", ""),
            "maximum_retry_count": restart.get("MaximumRetryCount", 0),
        },
        "group_add": _list(h.get("GroupAdd")),
        "cgroup_parent": h.get("CgroupParent"),
        "cgroup": h.get("Cgroup"),
        "cgroupns_mode": h.get("CgroupnsMode"),
        "uts_mode": h.get("UTSMode"),
        "device_cgroup_rules": _list(h.get("DeviceCgroupRules")),
        "extra_hosts": _list(h.get("ExtraHosts")),
        "dns": _list(h.get("Dns")),
        "links": _list(h.get("Links")),
        "init": h.get("Init"),
        "shm_size": h.get("ShmSize"),
        "isolation": h.get("Isolation"),
        "oom_kill_disable": h.get("OomKillDisable"),
        "auto_remove": h.get("AutoRemove"),
        "masked_paths": h.get("MaskedPaths"),
        "readonly_paths": h.get("ReadonlyPaths"),
        "entrypoint": _list(cfg.get("Entrypoint")),
        "working_dir": cfg.get("WorkingDir"),
        "env": _list(cfg.get("Env")),
        "labels": _map(cfg.get("Labels")),
        "cmd": _list(cfg.get("Cmd")),
    }


def verdict(mode: str, nonce: str, volume: str, run_dir: Path) -> object:
    """The reference verdict (None: the run passes) of one run recorded by the shell script:
    image.json (image inspect), created.json (container inspect after the create, before the
    start), running-before-stop (true/false), final.json (container inspect after the stop),
    stdout and stderr (docker logs)."""
    image = json.loads((run_dir / "image.json").read_text(encoding="utf-8"))[0]
    created = json.loads((run_dir / "created.json").read_text(encoding="utf-8"))[0]
    final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))[0]
    running_before_stop = (run_dir / "running-before-stop").read_text().strip() == "true"
    state = final["State"]
    case = {
        "mode": mode,
        "nonce": nonce,
        "recorded": {
            "image_id": image["Id"],
            "volume": volume,
            "container_name": f"{volume}-{mode}",
        },
        "create_labels": labels(),
        "observed": {
            "image": observed_image(image),
            "container": observed_container(created),
            # The bytes as docker logs returns them; a conforming image writes ASCII only.
            "stdout": (run_dir / "stdout").read_bytes().decode("utf-8"),
            "stderr": (run_dir / "stderr").read_bytes().decode("utf-8"),
            "oom_killed": state["OOMKilled"],
            "exited_before_stop": not running_before_stop,
            "running_after_stop": state["Running"],
            "exit_code": state["ExitCode"],
        },
    }
    reference = _reference()
    schema = _json("schemas/diagnostic-result.schema.json")
    result: object = reference.diagnostic_run_verdict(
        _protocol(), schema, run_profile("diagnostic"), case, _ownership()["label_namespace"]
    )
    return result


def _nul(items: list[str]) -> None:
    sys.stdout.write("".join(f"{item}\0" for item in items))


def main(argv: list[str]) -> int:
    command, args = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if command == "random-hex" and len(args) == 1:
            print(secrets.token_hex(int(args[0])))
        elif command == "volume-options" and not args:
            _nul(volume_options())
        elif command == "create-options" and len(args) == 2:
            _nul(create_options(args[0], args[1]))
        elif command == "image-config" and len(args) == 1:
            for line in image_config(json.load(sys.stdin), args[0]):
                print(f"ok: {line}")
        elif command == "verdict" and len(args) == 4:
            nonce = _matches(_protocol()["nonce_pattern"], args[1], "nonce")
            detail = verdict(args[0], nonce, args[2], Path(args[3]))
            if detail is not None:
                raise CheckError(f"{args[0]} run: the reference verdict is {detail!r}")
            print(f"ok: {args[0]} run passes the reference verdict (diagnostic_run_verdict)")
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except CheckError as exc:
        print(f"check-diagnostic-image: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
