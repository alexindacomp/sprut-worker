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
| `src/sprut_worker/agent/` | Node agent (S1, sprut-worker#2): mTLS `NodeRegistryService` client, register/preflight/heartbeat/poll/drain/leave, command digest and request_id dedup, supervisor (benchmark as a child with deadline, limits, output cap, process-group kill), preflight checks, device selection, profile statistics and freshness; `python -m sprut_worker agent --config <file>` (JSON config, see `agent/config.py`) |
| `src/sprut_worker/benchmark/` | Benchmark child: `python -m sprut_worker.benchmark run` (spec on stdin, result on stdout; a CPU run uses the standard library only and never imports torch) and `probe` (devices, real single-process CPU Gloo check with torch); S1 CPU workload is a pure-Python MLP fixture, the CUDA backend and the T15 timing check need a CUDA torch (not in this CPU-only image). The fake benchmark is selected only by the agent config `test_mode.fake_benchmark` (tests) |
| `src/sprut_worker/trainer/` | Trainer child of stage S2 (sprut-worker#7): `python -m sprut_worker.trainer run` runs one rank of a `collective_smoke` attempt (TrainerSpec on stdin, JSON-line events on stdout): TCPStore on rank 0 bound exactly to its address (`master_listen_fd`), PrefixStore per attempt, first message `trainer_hello` compared before any tensor collective, CPU Gloo on `GLOO_SOCKET_IFNAME`, status/count collective before every all_reduce, latency series, SmokeResult. Tests run three local processes through a static launcher (`tests/trainer/launcher.py`) |
| `src/sprut/` | **Generated** from `contracts/proto` by `scripts/gen-proto.sh` (package `sprut.v1`: messages, gRPC stubs, `.pyi` type stubs; `sprut.CONTRACTS_VERSION`). Never edit by hand |
| `contracts/` | Git submodule [`sprut-contracts`](https://github.com/alexindacomp/sprut-contracts), pinned to a release tag (v0.10.1; CI checks that the submodule commit is tag `v$(cat contracts/VERSION)`) |
| `tests/` | pytest; `tests/conformance/vectors.py` loads `contracts/test-vectors`; `tests/integration` needs a coordinator binary (`scripts/integration.sh`) |
| `requirements/` | Hashed locks written by `scripts/lock.sh`: `runtime.txt` (image, from PyPI), `dev.txt` (toolchain, from PyPI), `pytorch-cpu.txt` (CPU-only torch and torchvision, from the PyTorch CPU index; input `pytorch-cpu.in` generated from `pyproject.toml`), `tools.txt` (uv, the resolver) |
| `Dockerfile` | Stages `base` (the digest-pinned Python image), `deps`, `dev` (toolchain for `scripts/dev.sh`, not shipped) and `runtime` (the image, default target) |
| `scripts/` | `dev.sh`, `check.sh`, `check-image.sh`, `gen-proto.sh`, `lock.sh`, `integration.sh` |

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
the repository mounted at `/src`, as your user, without network, without
capabilities (`--cap-drop ALL --security-opt no-new-privileges`) and with at
most 512 processes/threads (`--pids-limit 512`).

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

`--check` runs on the host only (it needs git; the dev container refuses it).
Every proto must be in `contracts/proto/sprut/v1`: a proto in another package
fails the script until it is extended for that package.

protoc and its plugins come from the dev lock (`grpcio-tools`, `mypy-protobuf`).
After moving the submodule to a new contracts tag, run `scripts/gen-proto.sh`
and commit `contracts` and `src/sprut` together.

### Dependencies

Declared in `pyproject.toml` (`[project] dependencies` for the image,
`[dependency-groups] dev` for the toolchain) and locked with hashes of every
file of each pinned version:

```sh
scripts/lock.sh             # re-resolve, keeping current pins where allowed
scripts/lock.sh --upgrade   # move every pin to the newest allowed version
```

`lock.sh` runs `uv pip compile --generate-hashes --no-build` in the pinned base
image; uv itself is installed there from `requirements/tools.txt` with
`--require-hashes`. The dev lock is resolved with `runtime.txt` as constraints,
so tests run against exactly the versions the image ships. Every install (image,
dev container, CI) is `pip install --require-hashes --no-deps --only-binary :all:`.

PyTorch is the CPU-only build (`torch==2.14.1+cpu`, `torchvision==0.29.1+cpu`,
the newest matched release pair), pinned exactly in `pyproject.toml`. Two
indexes are used and never mixed: torch and torchvision come only from the
PyTorch CPU index (an *explicit* index in `[[tool.uv.index]]`, used only for
the packages `[tool.uv.sources]` routes to it), every other package, torch's
dependencies included, only from PyPI. `runtime.txt` and `dev.txt` leave the two
PyTorch packages out (`--no-emit-package`); they are locked alone in
`pytorch-cpu.txt`. Every install reads each lock with its single `--index-url`
(never an extra index), and `lock.sh` fails if a lock names another index or
holds a CUDA package (`nvidia-*`, `cuda-*`, `triton`). Moving torch means
editing both exact pins in `pyproject.toml` and running `lock.sh`.

CI job `locks` runs `scripts/lock.sh` and fails if `requirements/` changes, so
a dependency edited in `pyproject.toml` without re-locking is caught. It needs
the network and also fails when an index adds a file to an already pinned
version (the lock lists every file's hash): re-lock and commit then too.

### Integration test with the coordinator

```sh
scripts/integration.sh                                   # working copy ../SprutCoordinator
scripts/integration.sh --coordinator <path> [pytest args]
```

`tests/integration` runs the agent against the real `sprut-coordinator` over
mutual TLS (throw-away PKI, loopback, the operator certificate reads
`ListNodes`): register, preflight READY, heartbeats, a held command poll,
drain and leave. `integration.sh` builds a static coordinator binary with the
host Go (`$GO`, else `/usr/local/go/bin/go`) into a temporary directory, reading
the working copy only, and runs `pytest -m integration` in the dev container with
the binary mounted read-only (`SPRUT_COORDINATOR_BIN`). Without that variable
the tests are skipped, so `scripts/check.sh` and CI skip them. CI does not run
them: the coordinator repository is private. Not covered yet: a ProfileTask
round trip, because the coordinator binary has no way to enqueue a command (no
RPC by sprut-contracts#19 CR-6, no CLI).

### Image

```sh
docker build --build-arg VERSION=0.0.0-dev -t sprut-worker .
docker run --rm --network none sprut-worker version
scripts/check-image.sh sprut-worker 0.0.0-dev   # the image checks of CI
```

The image runs as the numeric user `65532:65532`, holds only the runtime locks
(with the CPU-only torch) and `src/` (root-owned, no group/other write,
read-only for the user), no pip and no build tools, no setuid/setgid files, no
credentials, no model weights. The build runs `pip check` on the installed
locks. `.dockerignore` is an allowlist of the locks and the sources. CI builds
and checks the image but never pushes it. Clients should still run it with
`--cap-drop ALL --security-opt no-new-privileges --read-only`.

## CI

`.github/workflows/ci.yml`: job `checks` (the contracts submodule is on the tag
of `contracts/VERSION`, then `scripts/check.sh lint|typecheck|test|codegen`),
job `locks` (`scripts/lock.sh` leaves `requirements/` unchanged) and job `image`
(build, then `scripts/check-image.sh`: user `65532:65532`; `version` with
`--network none` reports `contracts/VERSION`; the generated stubs, grpc and
torch import; no pip; `/opt/sprut-worker` root-owned without group/other
write; no setuid/setgid files; no model weight files; no file over 50 MiB
outside its allowlist). Every job has a timeout; a new push to a pull request
cancels its running CI. Actions are pinned by commit SHA; the workflow token is
`contents: read`. `.github/dependabot.yml` proposes weekly updates of the base
image digest (Python patch releases only), the actions and the Python locks
(not torch/torchvision); a Python update passes CI only after `scripts/lock.sh`.
