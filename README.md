# sprut-worker

Worker image of [Sprut](https://github.com/alexindacomp/sprut-docs): the code
that runs inside the Linux container the Sprut clients (Sprut Desktop on
Windows, the `sprut` CLI on Linux) start by digest — later the node
agent/supervisor, the diagnostic, training and inference adapters. The image
never contains model weights; models are downloaded later, in single mode.

Stage C0 (this skeleton): the project layout, the pinned toolchain, the
Protobuf code generated from `sprut-contracts`, the conformance-vector harness
and an image whose only command is `version`.

## Layout

| Path | Content |
|---|---|
| `src/sprut_worker/` | The worker package; `python -m sprut_worker version` |
| `src/sprut/` | **Generated** from `contracts/proto` by `scripts/gen-proto.sh` (package `sprut.v1`: messages, gRPC stubs, `.pyi` type stubs; `sprut.CONTRACTS_VERSION`). Never edit by hand |
| `contracts/` | Git submodule [`sprut-contracts`](https://github.com/alexindacomp/sprut-contracts), pinned to a release tag (v0.9.0) |
| `tests/` | pytest; `tests/conformance/vectors.py` loads `contracts/test-vectors` |
| `requirements/` | Hashed locks written by `scripts/lock.sh`: `runtime.txt` (image), `dev.txt` (toolchain), `tools.txt` (uv, the resolver) |
| `Dockerfile` | Stages `deps`, `dev` (toolchain for `scripts/dev.sh`, not shipped) and `runtime` (the image, default target) |
| `scripts/` | `dev.sh`, `check.sh`, `gen-proto.sh`, `lock.sh` |

The generated code lives in its own top-level package `sprut` (the Protobuf
package path `sprut/v1`), because protoc writes absolute imports such as
`from sprut.v1 import registry_pb2`; with `src/` on the import path they work
unchanged, without rewriting generated files.

## Python version: 3.12

The image runs CPython 3.12 (`python:3.12.16-slim-trixie`, pinned by digest),
and `pyproject.toml` requires `>=3.12,<3.13`. The worker image will later carry
PyTorch with CUDA and inference backends; 3.12 is the newest minor for which
that whole stack (PyTorch CUDA builds, inference engines, quantization and
attention kernels shipped as binary wheels) has broad wheel coverage, so the
GPU image will not have to build native extensions from source. It is also the
system Python of Ubuntu 24.04 LTS and has security support until October 2028.
The base image, `requires-python`, the locks (`--python-version 3.12`) and the
mypy/ruff targets all use the same minor; change them together.

## Development

Everything runs in the dev container (Dockerfile target `dev`: the pinned base
image with `requirements/dev.txt` installed by `pip --require-hashes`). The only
host requirements are bash, git and a local Docker Engine; nothing is installed
on the host. `scripts/dev.sh <command>` runs one command in that container with
the repository mounted at `/src`, as your user, without network.

```sh
git submodule update --init          # contracts/ at the pinned tag

scripts/check.sh                     # everything CI's checks job runs, in order:
scripts/check.sh lint                #   ruff check + ruff format --check
scripts/check.sh typecheck           #   mypy (strict; src/sprut_worker and tests)
scripts/check.sh test                #   pytest (unit + conformance)
scripts/check.sh codegen             #   scripts/gen-proto.sh --check

scripts/dev.sh pytest tests/conformance   # any single tool invocation
scripts/dev.sh ruff format                # apply formatting
```

### Generated code

```sh
scripts/gen-proto.sh           # regenerate src/sprut from contracts/proto
scripts/gen-proto.sh --check   # regenerate and fail if src/sprut differs from the git index
```

protoc and its plugins come from the dev lock (`grpcio-tools`, `mypy-protobuf`).
After moving the submodule to a new contracts tag, run `scripts/gen-proto.sh`
and commit `contracts` and `src/sprut` together.

### Dependencies

Declared in `pyproject.toml` (`[project] dependencies` for the image,
`[dependency-groups] dev` for the toolchain) and locked with hashes of every
PyPI file of each pinned version:

```sh
scripts/lock.sh             # re-resolve, keeping current pins where allowed
scripts/lock.sh --upgrade   # move every pin to the newest allowed version
```

`lock.sh` runs `uv pip compile --generate-hashes --no-build` in the pinned base
image; uv itself is installed there from `requirements/tools.txt` with
`--require-hashes`. The dev lock is resolved with `runtime.txt` as constraints,
so tests run against exactly the versions the image ships. Every install (image,
dev container, CI) is `pip install --require-hashes --no-deps --only-binary :all:`.

### Image

```sh
docker build --build-arg VERSION=0.0.0-dev -t sprut-worker .
docker run --rm --network none sprut-worker version
```

The image runs as the numeric user `65532:65532`, holds only the runtime lock
and `src/` (root-owned, read-only for the user), no build tools beyond the base
image, no credentials, no model weights. `.dockerignore` is an allowlist of the
locks and the sources. CI builds and checks the image but never pushes it.

## CI

`.github/workflows/ci.yml`: job `checks` (`scripts/check.sh lint|typecheck|test|codegen`)
and job `image` (build; user is `65532:65532`; `version` runs with
`--network none` and reports `contracts/VERSION`; no model weight files).
Actions are pinned by commit SHA; the workflow token is `contents: read`.
