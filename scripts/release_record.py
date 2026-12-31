#!/usr/bin/env python3
"""Release record and allowlist entry of one pushed image (.github/workflows/release.yml).

Standard library only, run on the release runner after the push and the pull back by digest.
Writes into --out:

  release-record-<target>.json   what was published and from what (repository, tag, digest,
                                 platform, media type, download and unpacked size, source commit,
                                 git tag, workflow run, Dockerfile target, base image, contracts
                                 version and the version of the purpose's protocol)
  allowlist-entry-<target>.json  the entry in the exact format of the contracts' bundled allowlist
                                 (schemas/image-allowlist.schema.json $defs/entry), validated
                                 against that schema with the contracts' own validator; pasted
                                 into registry/image-allowlist.json only by a sprut-contracts
                                 release

``release_record.py check-manifest <digest> <manifest file>`` runs only that manifest check (the
workflow runs it right after the push, before anything else).

The digest must be the content digest of a single-platform image manifest (contracts
docs/images-and-ownership.md section 1): the raw manifest the registry serves for it must hash to
it, have an image-manifest media type and no ``manifests`` member (no index, no attestations).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
IMAGE_MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)
PLATFORM = "linux/amd64"
# The protocol an image of the purpose implements: its registry file and the record's member.
PROTOCOLS = {
    "diagnostic": ("diagnostic-protocol.json", "diagnostic_protocol_version"),
    "cuda_smoke": ("cuda-smoke-protocol.json", "cuda_smoke_protocol_version"),
}
_BASE = re.compile(r"FROM (\S+@sha256:[0-9a-f]{64}) AS base")
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class RecordError(Exception):
    """The pushed image or the inputs do not meet the release rules."""


def _json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def base_image() -> str:
    """The digest-pinned reference of the Dockerfile's single ``FROM ... AS base`` line."""
    found = _BASE.findall((ROOT / "Dockerfile").read_text(encoding="utf-8"))
    if len(found) != 1:
        raise RecordError("Dockerfile: expected exactly one digest-pinned FROM ... AS base line")
    return str(found[0])


def manifest_facts(raw: bytes, digest: str) -> tuple[str, int]:
    """Media type and download size (config + layers) of the raw manifest of ``digest``."""
    if not _DIGEST.fullmatch(digest):
        raise RecordError(f"not an image digest: {digest!r}")
    if "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
        raise RecordError(f"the manifest bytes do not hash to {digest}")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise RecordError(f"{digest} is not a JSON object")
    media_type = manifest.get("mediaType")
    if media_type not in IMAGE_MANIFEST_TYPES or "manifests" in manifest:
        raise RecordError(f"{digest} is not a single-platform image manifest ({media_type})")
    sizes = [manifest["config"]["size"]] + [layer["size"] for layer in manifest["layers"]]
    if not all(type(size) is int and size >= 0 for size in sizes):
        raise RecordError("the manifest has a config or layer without a size")
    return media_type, sum(sizes)


def validate_entry(entry: dict[str, Any]) -> None:
    """The entry against schemas/image-allowlist.schema.json, as one entry of an allowlist."""
    path = CONTRACTS / "tools" / "validate.py"
    spec = importlib.util.spec_from_file_location("sprut_contracts_validate", path)
    if spec is None or spec.loader is None:
        raise RecordError(f"cannot load {path}")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    schema = _json_file(CONTRACTS / "schemas" / "image-allowlist.schema.json")
    document = {"kind": "image_allowlist", "schema_version": 1, "entries": [entry]}
    errors = reference.schema_errors(document, schema, schema)
    if errors:
        raise RecordError("allowlist entry: " + "; ".join(errors))


def build(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if not _VERSION.fullmatch(args.version) or args.git_tag != f"v{args.version}":
        raise RecordError(f"version {args.version!r} and tag {args.git_tag!r} do not match")
    if not _DIGEST.fullmatch(args.digest):
        raise RecordError(f"not an image digest: {args.digest!r}")
    if args.platform != PLATFORM:
        raise RecordError(f"platform {args.platform!r}, expected {PLATFORM}")
    media_type, download_size = manifest_facts(Path(args.manifest).read_bytes(), args.digest)
    record: dict[str, Any] = {
        "kind": "sprut_worker_image_release",
        "record_version": 1,
        "repository": args.repository,
        "tag": args.tag,
        "digest": args.digest,
        "reference": f"{args.repository}@{args.digest}",
        "platform": args.platform,
        "media_type": media_type,
        "download_size_bytes": download_size,
        "unpacked_size_bytes": args.unpacked_size,
        "purpose": args.purpose,
        "dockerfile_target": args.target,
        "version": args.version,
        "git_tag": args.git_tag,
        "source_repository": args.source_repository,
        "source_commit": args.source_commit,
        "workflow_run_url": args.run_url,
        "base_image": base_image(),
        "contracts_version": (CONTRACTS / "VERSION").read_text(encoding="utf-8").strip(),
    }
    if args.purpose in PROTOCOLS:
        registry_file, member = PROTOCOLS[args.purpose]
        record[member] = _json_file(CONTRACTS / "registry" / registry_file)["protocol_version"]
    entry = {
        "repository": args.repository,
        "digest": args.digest,
        "purpose": args.purpose,
        "platform": args.platform,
        "min_client_version": args.min_client_version,
    }
    validate_entry(entry)
    return record, entry


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    for name in (
        "target",
        "purpose",
        "repository",
        "tag",
        "version",
        "git-tag",
        "digest",
        "manifest",
        "platform",
        "source-repository",
        "source-commit",
        "run-url",
        "min-client-version",
        "out",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--unpacked-size", required=True, type=int)
    return parser


def check_manifest(digest: str, path: str) -> int:
    """``check-manifest <digest> <file>``: the release workflow's check right after the push."""
    try:
        media_type, download_size = manifest_facts(Path(path).read_bytes(), digest)
    except (RecordError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"release-record: {exc}", file=sys.stderr)
        return 1
    print(f"ok: {digest} is a single-platform image manifest ({media_type}, {download_size} bytes)")
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["check-manifest"]:
        if len(argv) != 3:
            print(
                "usage: release_record.py check-manifest <digest> <manifest file>", file=sys.stderr
            )
            return 2
        return check_manifest(argv[1], argv[2])
    args = _parser().parse_args(argv)
    try:
        record, entry = build(args)
    except (RecordError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"release-record: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (
        (f"release-record-{args.target}.json", record),
        (f"allowlist-entry-{args.target}.json", entry),
    ):
        (out / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
