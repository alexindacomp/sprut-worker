"""scripts/release_record.py: the manifest check and the release record of a pushed image (#13).

Normative: sprut-contracts docs/images-and-ownership.md section 1 (the ImageDigest is the content
digest of an image manifest; ImageReference and repository format) and section 2 (the allowlist
entry: repository, digest, purpose, platform linux/amd64, min_client_version),
schemas/image-allowlist.schema.json (validated here with the contracts' own validator), and the
diagnostic protocol version of registry/diagnostic-protocol.json carried by the record (CR-57,
SEC-15: a diagnostic image is allowlisted only for the protocol version it implements).

Synthetic manifests in temporary directories (with spaces and Cyrillic in the path): no Docker,
no registry, no network. SHA256SUMS is written by the workflow (sha256sum), not by the script.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.conformance.vectors import CONTRACTS_DIR, REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "release_record.py"
REPOSITORY = "ghcr.io/alexindacomp/sprut-worker"
SOURCE = "https://github.com/alexindacomp/sprut-worker"
COMMIT = "0123456789abcdef0123456789abcdef01234567"

DOCKER_V2 = "application/vnd.docker.distribution.manifest.v2+json"
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
OCI_INDEX = "application/vnd.oci.image.index.v1+json"
DOCKER_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
CONFIG_TYPES = {
    DOCKER_V2: "application/vnd.docker.container.image.v1+json",
    OCI_MANIFEST: "application/vnd.oci.image.config.v1+json",
}
LAYER_TYPES = {
    DOCKER_V2: "application/vnd.docker.image.rootfs.diff.tar.gzip",
    OCI_MANIFEST: "application/vnd.oci.image.layer.v1.tar+gzip",
}
CONFIG_SIZE = 1469
LAYER_SIZES = (29_753_000, 3_412, 0)
DOWNLOAD_SIZE = 29_757_881  # CONFIG_SIZE + sum(LAYER_SIZES), written out on purpose


def _blob(n: int) -> str:
    return f"sha256:{n:064x}"


def _image_manifest(media_type: str = DOCKER_V2) -> dict[str, Any]:
    return {
        "schemaVersion": 2,
        "mediaType": media_type,
        "config": {"mediaType": CONFIG_TYPES[media_type], "size": CONFIG_SIZE, "digest": _blob(1)},
        "layers": [
            {"mediaType": LAYER_TYPES[media_type], "size": size, "digest": _blob(10 + i)}
            for i, size in enumerate(LAYER_SIZES)
        ],
    }


def _index(media_type: str = OCI_INDEX, *, attestation: bool = True) -> dict[str, Any]:
    """What a default ``docker buildx build --push`` serves: an index, with an attestation."""
    manifests: list[dict[str, Any]] = [
        {
            "mediaType": OCI_MANIFEST,
            "digest": _blob(2),
            "size": 1234,
            "platform": {"architecture": "amd64", "os": "linux"},
        }
    ]
    if attestation:
        manifests.append(
            {
                "mediaType": OCI_MANIFEST,
                "digest": _blob(3),
                "size": 566,
                "annotations": {
                    "vnd.docker.reference.digest": _blob(2),
                    "vnd.docker.reference.type": "attestation-manifest",
                },
                "platform": {"architecture": "unknown", "os": "unknown"},
            }
        )
    return {"schemaVersion": 2, "mediaType": media_type, "manifests": manifests}


def _edited(document: dict[str, Any], path: tuple[str | int, ...], value: object) -> dict[str, Any]:
    """A copy with the member at ``path`` replaced by ``value``, or removed for ``...``."""
    result = copy.deepcopy(document)
    target: Any = result
    for key in path[:-1]:
        target = target[key]
    if value is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return result


def _raw(document: object) -> bytes:
    # A registry serves its own bytes, not canonical JSON: the digest is of exactly these bytes.
    return json.dumps(document, indent=3).encode("utf-8")


def _digest(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rr() -> ModuleType:
    """The script, loaded by path as the workflow runs it (it is not part of the package)."""
    return _load("release_record_under_test", SCRIPT)


@pytest.fixture(scope="module")
def validator() -> ModuleType:
    """contracts/tools/validate.py, independently of the script's own loading of it."""
    return _load("sprut_contracts_validate_release", CONTRACTS_DIR / "tools" / "validate.py")


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    path = tmp_path / "релиз с пробелом"  # noqa: RUF001 - a Cyrillic path on purpose
    path.mkdir()
    return path


def _manifest_file(workdir: Path, raw: bytes) -> Path:
    path = workdir / "manifest.json"
    path.write_bytes(raw)
    return path


def _record_argv(manifest: Path, digest: str, out: Path, /, **overrides: str) -> list[str]:
    """The arguments the release workflow passes; ``overrides`` by option name with ``_``."""
    values = {
        "target": "diagnostic",
        "purpose": "diagnostic",
        "repository": REPOSITORY,
        "tag": "0.1.0-diagnostic",
        "version": "0.1.0",
        "git_tag": "v0.1.0",
        "digest": digest,
        "manifest": str(manifest),
        "platform": "linux/amd64",
        "source_repository": SOURCE,
        "source_commit": COMMIT,
        "run_url": f"{SOURCE}/actions/runs/4242",
        "min_client_version": "0.1.0",
        "out": str(out),
        "unpacked_size": "71234567",
    }
    values.update(overrides)
    argv: list[str] = []
    for name, value in values.items():
        argv += [f"--{name.replace('_', '-')}", value]
    return argv


def _allowlist_errors(validator: ModuleType, entry: object) -> list[str]:
    schema = json.loads(
        (CONTRACTS_DIR / "schemas" / "image-allowlist.schema.json").read_text(encoding="utf-8")
    )
    document = {"kind": "image_allowlist", "schema_version": 1, "entries": [entry]}
    errors: list[str] = validator.schema_errors(document, schema, schema)
    return errors


# check-manifest: the workflow's check right after the push (images-and-ownership.md section 1).


@pytest.mark.parametrize("media_type", [DOCKER_V2, OCI_MANIFEST], ids=["docker-v2", "oci"])
def test_check_manifest_accepts_one_single_platform_image_manifest(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], media_type: str
) -> None:
    raw = _raw(_image_manifest(media_type))
    path = _manifest_file(workdir, raw)

    code = rr.main(["check-manifest", _digest(raw), str(path)])

    out, err = capsys.readouterr()
    assert code == 0
    assert err == ""
    assert _digest(raw) in out
    assert media_type in out
    assert f"{DOWNLOAD_SIZE} bytes" in out


_IMAGE = _image_manifest()
_OCI = _image_manifest(OCI_MANIFEST)

# Every case hashes to its digest: only the content is wrong.
NOT_ONE_IMAGE_MANIFEST = {
    "oci-index": _raw(_index(attestation=False)),
    "docker-manifest-list": _raw(_index(DOCKER_LIST, attestation=False)),
    "index-with-attestation": _raw(_index()),
    "image-media-type-with-manifests-member": _raw(_OCI | {"manifests": _index()["manifests"]}),
    "index-labelled-as-image-manifest": _raw(_index() | {"mediaType": OCI_MANIFEST}),
    "no-media-type": _raw(_edited(_OCI, ("mediaType",), ...)),
    "artifact-media-type": _raw(
        _IMAGE | {"mediaType": "application/vnd.oci.artifact.manifest.v1+json"}
    ),
    "schema-1": _raw(
        _IMAGE | {"mediaType": "application/vnd.docker.distribution.manifest.v1+json"}
    ),
    "json-array": _raw([_IMAGE]),
    "json-string": _raw("manifest"),
    "not-json": b'{"schemaVersion": 2,',
    "not-utf-8": b"\xff\xfe{}",
    "empty": b"",
    "no-config": _raw(_edited(_IMAGE, ("config",), ...)),
    "no-layers": _raw(_edited(_IMAGE, ("layers",), ...)),
    "layer-without-size": _raw(_edited(_IMAGE, ("layers", 0, "size"), ...)),
    "size-string": _raw(_edited(_IMAGE, ("config", "size"), "1469")),
    "size-float": _raw(_edited(_IMAGE, ("layers", 0, "size"), 1.5)),
    "size-negative": _raw(_edited(_IMAGE, ("layers", 1, "size"), -1)),
    "size-null": _raw(_edited(_IMAGE, ("layers", 2, "size"), None)),
    # QA-1: a JSON boolean is not an integer size (Python's bool is an int subclass).
    "size-boolean": _raw(_edited(_IMAGE, ("config", "size"), True)),
}


@pytest.mark.parametrize("raw", NOT_ONE_IMAGE_MANIFEST.values(), ids=NOT_ONE_IMAGE_MANIFEST.keys())
def test_check_manifest_refuses_what_is_not_one_image_manifest(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], raw: bytes
) -> None:
    path = _manifest_file(workdir, raw)

    code = rr.main(["check-manifest", _digest(raw), str(path)])

    out, err = capsys.readouterr()
    assert code == 1
    assert out == ""
    assert err.startswith("release-record: ")


@pytest.mark.parametrize(
    "served",
    [
        pytest.param(lambda raw: raw + b"\n", id="one-byte-more"),
        pytest.param(lambda raw: json.dumps(json.loads(raw)).encode(), id="reformatted"),
        pytest.param(lambda raw: _raw(_index()), id="other-document"),
    ],
)
def test_check_manifest_refuses_bytes_that_do_not_hash_to_the_digest(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], served: Any
) -> None:
    raw = _raw(_IMAGE)
    path = _manifest_file(workdir, served(raw))

    code = rr.main(["check-manifest", _digest(raw), str(path)])

    assert code == 1
    assert "do not hash to" in capsys.readouterr().err


@pytest.mark.parametrize(
    "digest",
    [
        pytest.param(lambda d: d.upper(), id="uppercase"),
        pytest.param(lambda d: "sha256:" + d[7:].upper(), id="uppercase-hex"),
        pytest.param(lambda d: d[7:], id="no-algorithm"),
        pytest.param(lambda d: "sha512:" + d[7:], id="sha512"),
        pytest.param(lambda d: d[:-1], id="63-digits"),
        pytest.param(lambda d: d + "\n", id="line-end"),
        pytest.param(lambda d: f"{REPOSITORY}@{d}", id="reference-not-digest"),
        pytest.param(lambda d: "", id="empty"),
    ],
)
def test_check_manifest_refuses_a_malformed_digest(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], digest: Any
) -> None:
    raw = _raw(_IMAGE)
    path = _manifest_file(workdir, raw)

    code = rr.main(["check-manifest", digest(_digest(raw)), str(path)])

    assert code == 1
    assert "not an image digest" in capsys.readouterr().err


def test_check_manifest_of_a_missing_file_fails(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = rr.main(["check-manifest", _blob(7), str(workdir / "absent.json")])

    out, err = capsys.readouterr()
    assert code == 1
    assert out == ""
    assert err.startswith("release-record: ")


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["check-manifest"], id="none"),
        pytest.param(["check-manifest", _blob(7)], id="digest-only"),
        pytest.param(["check-manifest", _blob(7), "manifest.json", "extra"], id="three"),
    ],
)
def test_check_manifest_with_another_argument_count_exits_2(
    rr: ModuleType, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    code = rr.main(argv)

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert err.startswith("usage: release_record.py check-manifest")


# Record mode: the release record and the allowlist entry (images-and-ownership.md section 2).


def _expected_base_image() -> str:
    lines = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    bases = [x.split()[1] for x in lines if x.startswith("FROM ") and x.endswith(" AS base")]
    assert len(bases) == 1
    return bases[0]


@pytest.mark.parametrize("media_type", [DOCKER_V2, OCI_MANIFEST], ids=["docker-v2", "oci"])
def test_record_writes_the_release_record_and_the_exact_allowlist_entry(
    rr: ModuleType,
    validator: ModuleType,
    workdir: Path,
    capsys: pytest.CaptureFixture[str],
    media_type: str,
) -> None:
    raw = _raw(_image_manifest(media_type))
    digest = _digest(raw)
    out = workdir / "release out"

    code = rr.main(_record_argv(_manifest_file(workdir, raw), digest, out))

    assert code == 0
    assert capsys.readouterr() == ("", "")
    assert sorted(x.name for x in out.iterdir()) == [
        "allowlist-entry-diagnostic.json",
        "release-record-diagnostic.json",
    ]
    entry_text = (out / "allowlist-entry-diagnostic.json").read_text(encoding="utf-8")
    record_text = (out / "release-record-diagnostic.json").read_text(encoding="utf-8")
    assert entry_text.endswith("}\n")
    assert record_text.endswith("}\n")
    entry = json.loads(entry_text)
    # The contracts' entry format: these members in this order, nothing else.
    assert list(entry.items()) == [
        ("repository", REPOSITORY),
        ("digest", digest),
        ("purpose", "diagnostic"),
        ("platform", "linux/amd64"),
        ("min_client_version", "0.1.0"),
    ]
    assert _allowlist_errors(validator, entry) == []
    proto = json.loads(
        (CONTRACTS_DIR / "registry" / "diagnostic-protocol.json").read_text(encoding="utf-8")
    )
    assert json.loads(record_text) == {
        "kind": "sprut_worker_image_release",
        "record_version": 1,
        "repository": REPOSITORY,
        "tag": "0.1.0-diagnostic",
        "digest": digest,
        "reference": f"{REPOSITORY}@{digest}",
        "platform": "linux/amd64",
        "media_type": media_type,
        "download_size_bytes": DOWNLOAD_SIZE,
        "unpacked_size_bytes": 71234567,
        "purpose": "diagnostic",
        "dockerfile_target": "diagnostic",
        "version": "0.1.0",
        "git_tag": "v0.1.0",
        "source_repository": SOURCE,
        "source_commit": COMMIT,
        "workflow_run_url": f"{SOURCE}/actions/runs/4242",
        "base_image": _expected_base_image(),
        "contracts_version": (CONTRACTS_DIR / "VERSION").read_text(encoding="utf-8").strip(),
        "diagnostic_protocol_version": proto["protocol_version"],
    }


def test_the_base_image_of_the_record_is_pinned_by_digest(rr: ModuleType) -> None:
    assert re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", rr.base_image())


def test_a_cuda_smoke_record_carries_the_version_of_its_protocol(
    rr: ModuleType, validator: ModuleType, workdir: Path
) -> None:
    raw = _raw(_OCI)
    out = workdir / "out"
    argv = _record_argv(
        _manifest_file(workdir, raw),
        _digest(raw),
        out,
        target="cuda-smoke",
        purpose="cuda_smoke",
        tag="0.1.0-cuda-smoke",
    )

    code = rr.main(argv)

    assert code == 0
    record = json.loads((out / "release-record-cuda-smoke.json").read_text(encoding="utf-8"))
    entry = json.loads((out / "allowlist-entry-cuda-smoke.json").read_text(encoding="utf-8"))
    proto = json.loads(
        (CONTRACTS_DIR / "registry" / "cuda-smoke-protocol.json").read_text(encoding="utf-8")
    )
    assert record["cuda_smoke_protocol_version"] == proto["protocol_version"]
    assert "diagnostic_protocol_version" not in record
    assert record["dockerfile_target"] == "cuda-smoke"
    assert record["purpose"] == entry["purpose"] == "cuda_smoke"
    assert _allowlist_errors(validator, entry) == []


def test_the_entries_of_one_release_form_an_allowlist_the_contracts_accept(
    rr: ModuleType, validator: ModuleType, workdir: Path
) -> None:
    # The rules of tools/validate.py that apply to the bundled list a contracts release would
    # paste these entries into; the released digests themselves are pinned only there.
    out = workdir / "out"
    entries: list[dict[str, Any]] = []
    for target, purpose, manifest in (
        ("diagnostic", "diagnostic", _IMAGE),
        ("cuda-smoke", "cuda_smoke", _OCI),
    ):
        raw = _raw(manifest)
        argv = _record_argv(
            _manifest_file(workdir, raw), _digest(raw), out, target=target, purpose=purpose
        )
        assert rr.main(argv) == 0
        text = (out / f"allowlist-entry-{target}.json").read_text(encoding="utf-8")
        entries.append(json.loads(text))
    document = {"kind": "image_allowlist", "schema_version": 1, "entries": entries}
    loading = validator.Report()
    context = validator.load_repo(loading)
    validator.check_schemas(context, loading)
    assert loading.errors == []

    def rule_errors(entries: list[dict[str, Any]]) -> list[str]:
        context["files"]["registry/image-allowlist.json"] = {**document, "entries": entries}
        report = validator.Report()
        validator.check_run_profiles(context, report)
        errors: list[str] = report.errors
        return errors

    assert validator.allowlist_digests(document, context, "0.1.0") == [
        f"{REPOSITORY}@{entry['digest']}" for entry in entries
    ]
    assert validator.allowlist_digests(document, context, "0.0.9") == []
    assert rule_errors(entries) == []
    # The rule is alive: the same image as a worker has no defined run profile.
    assert rule_errors([entries[0], entries[1] | {"purpose": "worker"}]) != []


def test_a_worker_record_carries_no_diagnostic_protocol_version(
    rr: ModuleType, validator: ModuleType, workdir: Path
) -> None:
    # The S0 runtime target goes through the same script with purpose worker.
    raw = _raw(_OCI)
    out = workdir / "out"
    argv = _record_argv(
        _manifest_file(workdir, raw),
        _digest(raw),
        out,
        target="runtime",
        purpose="worker",
        tag="0.2.0",
        version="0.2.0",
        git_tag="v0.2.0",
    )

    code = rr.main(argv)

    assert code == 0
    record = json.loads((out / "release-record-runtime.json").read_text(encoding="utf-8"))
    entry = json.loads((out / "allowlist-entry-runtime.json").read_text(encoding="utf-8"))
    assert not [member for member in record if member.endswith("_protocol_version")]
    assert record["dockerfile_target"] == "runtime"
    assert record["purpose"] == entry["purpose"] == "worker"
    assert _allowlist_errors(validator, entry) == []


RECORD_REFUSALS = [
    pytest.param({"git_tag": "0.1.0"}, id="tag-without-v"),
    pytest.param({"git_tag": "v0.1.1"}, id="tag-of-another-version"),
    pytest.param({"git_tag": "v0.1.0-rc.1"}, id="pre-release-tag"),
    pytest.param({"version": "0.1", "git_tag": "v0.1"}, id="version-two-parts"),
    pytest.param({"version": "01.0.0", "git_tag": "v01.0.0"}, id="version-leading-zero"),
    pytest.param({"version": "0.1.0-rc.1", "git_tag": "v0.1.0-rc.1"}, id="pre-release-version"),
    pytest.param({"digest": "sha256:" + "A" * 64}, id="digest-uppercase"),
    pytest.param({"digest": "sha256:" + "a" * 63}, id="digest-63-digits"),
    pytest.param({"digest": _blob(99)}, id="digest-of-other-bytes"),
    pytest.param({"platform": "linux/arm64"}, id="platform-arm64"),
    pytest.param({"platform": "linux/amd64/v3"}, id="platform-variant"),
    pytest.param({"platform": "windows/amd64"}, id="platform-windows"),
    pytest.param({"repository": "ghcr.io/AlexInDaComp/sprut-worker"}, id="repository-uppercase"),
    pytest.param({"repository": "sprut-worker"}, id="repository-short-name"),
    pytest.param({"repository": "ghcr.io:443/alexindacomp/sprut-worker"}, id="repository-port"),
    pytest.param({"repository": f"{REPOSITORY}:0.1.0"}, id="repository-with-tag"),
    pytest.param({"min_client_version": "0.1"}, id="min-client-two-parts"),
    pytest.param({"min_client_version": "v0.1.0"}, id="min-client-with-v"),
    pytest.param({"min_client_version": "0.1.0-rc.1"}, id="min-client-pre-release"),
    pytest.param({"min_client_version": "1234567.0.0"}, id="min-client-too-long"),
    pytest.param({"min_client_version": ""}, id="min-client-empty"),
    pytest.param({"purpose": "runtime"}, id="purpose-not-in-contracts"),
]


@pytest.mark.parametrize("overrides", RECORD_REFUSALS)
def test_record_refusals_exit_1_and_write_no_file(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], overrides: dict[str, str]
) -> None:
    raw = _raw(_IMAGE)
    out = workdir / "out"

    code = rr.main(_record_argv(_manifest_file(workdir, raw), _digest(raw), out, **overrides))

    _, err = capsys.readouterr()
    assert code == 1
    assert err.startswith("release-record: ")
    assert not out.exists()


@pytest.mark.parametrize(
    "case", ["index-with-attestation", "docker-manifest-list", "size-negative", "not-json"]
)
def test_record_refuses_a_manifest_that_is_not_one_image_manifest(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    raw = NOT_ONE_IMAGE_MANIFEST[case]
    out = workdir / "out"

    code = rr.main(_record_argv(_manifest_file(workdir, raw), _digest(raw), out))

    assert code == 1
    assert capsys.readouterr().err.startswith("release-record: ")
    assert not out.exists()


def test_record_of_a_missing_manifest_file_writes_no_file(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = workdir / "out"

    code = rr.main(_record_argv(workdir / "absent.json", _blob(7), out))

    assert code == 1
    assert capsys.readouterr().err.startswith("release-record: ")
    assert not out.exists()


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda argv: argv[:-2], id="missing-option"),
        pytest.param(lambda argv: [*argv[:-1], "71 MB"], id="unpacked-size-not-integer"),
        pytest.param(lambda argv: [*argv, "--max-client-version", "9.0.0"], id="unknown-option"),
        pytest.param(lambda argv: [*argv, "extra"], id="positional"),
        pytest.param(lambda argv: [], id="none"),
    ],
)
def test_record_with_wrong_arguments_exits_2_and_writes_no_file(
    rr: ModuleType, workdir: Path, capsys: pytest.CaptureFixture[str], edit: Any
) -> None:
    raw = _raw(_IMAGE)
    out = workdir / "out"
    argv = _record_argv(_manifest_file(workdir, raw), _digest(raw), out)
    assert argv[-2] == "--unpacked-size"

    with pytest.raises(SystemExit) as stopped:
        rr.main(edit(argv))

    assert stopped.value.code == 2
    assert "usage:" in capsys.readouterr().err
    assert not out.exists()


# As the workflow runs it: python3 -I scripts/release_record.py, from another working directory.


def test_the_script_runs_isolated_from_any_working_directory(
    validator: ModuleType, workdir: Path
) -> None:
    raw = _raw(_OCI)
    digest = _digest(raw)
    manifest = _manifest_file(workdir, raw)
    out = workdir / "release"

    checked = subprocess.run(  # noqa: S603
        [sys.executable, "-I", str(SCRIPT), "check-manifest", digest, str(manifest)],
        cwd=workdir,
        capture_output=True,
        timeout=60,
        check=False,
    )
    recorded = subprocess.run(  # noqa: S603
        [sys.executable, "-I", str(SCRIPT), *_record_argv(manifest, digest, out)],
        cwd=workdir,
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert checked.returncode == 0, checked.stderr
    assert recorded.returncode == 0, recorded.stderr
    assert recorded.stdout == b""
    entry = json.loads((out / "allowlist-entry-diagnostic.json").read_bytes())
    assert entry["digest"] == digest
    assert _allowlist_errors(validator, entry) == []
