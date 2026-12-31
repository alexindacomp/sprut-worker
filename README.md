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
| `src/sprut_worker/diagnostic/` | Diagnostic program of the smoke test (sprut-worker#12; contracts `docs/diagnostic-protocol.md`, protocol version 1): `write <nonce>` (compute, write the token to `/sprut/state`) or `read` (read it back), the stderr marker, one result line on stdout, then wait for SIGTERM (exit 0; exit 3 after 300 s without one). Standard library only; the only worker code in the diagnostic image |
| `src/sprut_worker/cuda_smoke/` | Program of the CUDA smoke test (stage S−1, sprut-worker#18; the same document, section 7, CUDA smoke protocol version 1): `cuda <nonce>` opens the one visible GPU, runs a float32 train step and an exact check product on it, writes the stderr marker and one result line, then waits for SIGTERM. Needs torch; the only other worker code in its image is the stop handling it shares with the diagnostic program |
| `src/sprut/` | **Generated** from `contracts/proto` by `scripts/gen-proto.sh` (package `sprut.v1`: messages, gRPC stubs, `.pyi` type stubs; `sprut.CONTRACTS_VERSION`). Never edit by hand |
| `contracts/` | Git submodule [`sprut-contracts`](https://github.com/alexindacomp/sprut-contracts), pinned to a release tag (v0.12.0; CI checks that the submodule commit is tag `v$(cat contracts/VERSION)`) |
| `tests/` | pytest; `tests/conformance/vectors.py` loads `contracts/test-vectors`; `tests/integration` needs a coordinator binary (`scripts/integration.sh`) |
| `requirements/` | Hashed locks written by `scripts/lock.sh`: `runtime.txt` (image, from PyPI), `dev.txt` (toolchain, from PyPI), `pytorch-cpu.txt` (CPU-only torch and torchvision, from the PyTorch CPU index; input `pytorch-cpu.in` generated from `pyproject.toml`), `pytorch-cuda.txt` and `cuda-smoke.txt` (the CUDA smoke image: the CUDA build of torch from its PyTorch index, its dependencies with the CUDA libraries from PyPI), `tools.txt` (uv, the resolver) |
| `Dockerfile` | Stages `base` (the digest-pinned Python image), `deps`, `dev` (toolchain for `scripts/dev.sh`, not shipped), `hardened` (no pip, no setuid/setgid, user 65532), `diagnostic-src` and `diagnostic` (the diagnostic image, `--target diagnostic`), `cuda-smoke-src`, `cuda-smoke-libs` and `cuda-smoke` (the CUDA smoke image, `--target cuda-smoke`) and `runtime` (the worker image, default target) |
| `scripts/` | `dev.sh`, `check.sh`, `check-image.sh`, `check-diagnostic-image.sh` (+ its helper `diagnostic_check.py`), `check-cuda-smoke-image.sh` and `cuda-smoke-gpu.sh` (the run on a real GPU, by hand; helper of both: `cuda_smoke_check.py`), `ci-free-disk.sh` (GitHub runners only), `release_record.py`, `gen-proto.sh`, `lock.sh`, `integration.sh` |
| `.github/workflows/` | `ci.yml` (CI), `release.yml` (publishing, see [Releasing](#releasing)) |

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

The CUDA smoke image alone uses a CUDA build, pinned once in `pyproject.toml`
(`[dependency-groups] cuda-smoke`, `torch==2.14.1+cu130`) and locked apart from
everything else: `pytorch-cuda.txt` holds torch from
`https://download.pytorch.org/whl/cu130` (the index follows from the `+cu130` of
the pin), `cuda-smoke.txt` its dependencies from PyPI.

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

### Diagnostic image

```sh
docker build --target diagnostic --build-arg VERSION=0.0.0-dev -t sprut-worker-diagnostic .
scripts/check-diagnostic-image.sh sprut-worker-diagnostic 0.0.0-dev   # the checks of CI
```

The image of the clients' smoke test (contracts `docs/diagnostic-protocol.md`,
`registry/diagnostic-protocol.json`; CF16). It is the `hardened` base (no pip,
no setuid/setgid files, user `65532:65532`) plus `src/sprut_worker/diagnostic`
and the package root, compiled, root-owned, in the interpreter's
site-packages; no locks, no torch, grpc or protobuf (about 45 MB packed).
`ENTRYPOINT ["/usr/local/bin/python3", "-I", "-m", "sprut_worker.diagnostic"]`
(`-I`: no `PYTHON*` variable, user site or working directory is used), no `CMD`
(no arguments: exit 2), `WORKDIR /`, no `VOLUME`, no `HEALTHCHECK`.
`/sprut/state` is owned by `65532:65532` with mode 0700, so a new named volume
mounted there is writable for the user (Docker copies the ownership into it).
Labels: the OCI title `sprut-worker-diagnostic`, source and version, and
`io.github.alexindacomp.sprut-worker.diagnostic.protocol-version=1` — never a
label in the Sprut namespace `io.github.alexindacomp.sprut.`, which belongs to
the clients' ownership labels.

`scripts/check-diagnostic-image.sh` checks the image config and filesystem, then
runs the smoke test as a client does: a new volume `sprut-diag-<32 hex>`, a
`write <nonce>` and a `read` container (`sprut-diag-<32 hex>-write/-read`,
`docker create` then `docker start`) with exactly the options of the
`diagnostic` profile of `contracts/registry/run-profiles.json` (read from the
file, limits substituted), each judged by the contracts' reference verdict
(`diagnostic_run_verdict` of `contracts/tools/validate.py`: the container
inspect, the result line and the compute value recomputed on the host, the
stderr marker, `docker stop -t 2` → exit 0), then refused arguments (exit 2,
nothing on stdout). It removes only the containers and the volume it created.

### CUDA smoke image

```sh
docker build --target cuda-smoke --build-arg VERSION=0.0.0-dev -t sprut-worker-cuda-smoke .
scripts/check-cuda-smoke-image.sh sprut-worker-cuda-smoke 0.0.0-dev   # the checks of CI, no GPU
```

The image of the clients' GPU check (contracts `docs/diagnostic-protocol.md`
section 7, `registry/cuda-smoke-protocol.json`, run profile `cuda_smoke`; TC19,
TC22). `cuda <nonce>` requires exactly one visible GPU, reports its UUID, name,
compute capability and memory, runs one train step in float32 and the check
product of section 7.4 on it, and then behaves as the diagnostic image: marker,
one result line, wait for SIGTERM. A failed check is a result line with
`status: fail` and a `detail`; the reason is on stderr after the marker.

It is built like the diagnostic image (`hardened`, user `65532:65532`,
`python3 -I` entry point, no `CMD`, `/sprut/state`, labels with the prefix
`io.github.alexindacomp.sprut-worker.cuda-smoke.`) plus the CUDA build of torch,
and sets no `NVIDIA_*` variable. No torchvision, no model weights. Size: about
2.9 GB to download, 4.8 GB unpacked, nearly all of it CUDA libraries; parts of
the wheels the program never uses (triton, headers, static libraries) are
removed.

**CUDA variant: cu130** (torch 2.14.1). It covers the GPUs the product targets
in one image:

| GPU generation | Compute capability | In the cu130 build |
|---|---|---|
| Turing (RTX 20, GTX 16) | 7.5 | yes |
| Ampere (RTX 30) | 8.0, 8.6 | yes |
| Ada (RTX 40) | 8.9 | yes, with the 8.6 kernels |
| Hopper | 9.0 | yes |
| Blackwell (RTX 50) | 10.0, 12.0 | yes |
| Pascal and Volta (GTX 10) | below 7.5 | no |

It needs an NVIDIA driver of branch **580 or newer**; an older driver ends in
`cuda_device` `fail`, `cuda_unavailable`, or a refused container start. The
alternative cu126 would run from driver 525 on, but has no kernels for Blackwell.
To change the variant or the torch version, edit the one pin in
`pyproject.toml`, run `scripts/lock.sh`, rebuild, and update this table and the
lists at the top of `scripts/check-cuda-smoke-image.sh`.

`scripts/check-cuda-smoke-image.sh` needs no GPU: image config and filesystem,
the import of torch with every library resolved, the train step and the check
product on the CPU, all under the limits of the profile, then one run with the
exact options of the profile except `--gpus`, for which the reference verdict
(`cuda_smoke_run_verdict` of `contracts/tools/validate.py`) must be
`cuda_device_failed`, and refused arguments.

**On a real GPU** (by hand; needs the driver, the NVIDIA Container Toolkit
configured for Docker, `nvidia-smi` and python3; it installs nothing):

```sh
docker pull ghcr.io/alexindacomp/sprut-worker@sha256:<digest>     # or a local build
# Linux: the first GPU of nvidia-smi, --gpus device=<UUID>
scripts/cuda-smoke-gpu.sh ghcr.io/alexindacomp/sprut-worker@sha256:<digest>
# Docker Engine inside WSL2 on Windows: --gpus all, only with exactly one GPU
scripts/cuda-smoke-gpu.sh ghcr.io/alexindacomp/sprut-worker@sha256:<digest> --gpus-all
```

It runs the container exactly as a client does, prints the reference verdict
(exit status 0 only for `pass`), the device facts and the measurements next to
their limits: time to the result line (180 s), `memory.peak` (4 GiB),
`pids.peak` (256), stop time (10 s), CPU time (2 CPUs) and the GPU memory. These
numbers confirm or correct the limits of the profile in sprut-contracts.
`memory.peak` includes the page cache of the libraries, which the kernel gives
back under pressure; the row below it shows both parts.

## CI

`.github/workflows/ci.yml`: job `checks` (the contracts submodule is on the tag
of `contracts/VERSION`, then `scripts/check.sh lint|typecheck|test|codegen`),
job `locks` (`scripts/lock.sh` leaves `requirements/` unchanged) and job `image`
(build, then `scripts/check-image.sh`: user `65532:65532`; `version` with
`--network none` reports `contracts/VERSION`; the generated stubs, grpc and
torch import; no pip; `/opt/sprut-worker` root-owned without group/other
write; no setuid/setgid files; no model weight files; no file over 50 MiB
outside its allowlist; then `docker build --target diagnostic` and
`scripts/check-diagnostic-image.sh`), and job `cuda-smoke-image` (`docker build
--target cuda-smoke` and `scripts/check-cuda-smoke-image.sh`, after
`scripts/ci-free-disk.sh` removed unused toolchains of the GitHub runner; no GPU
there, so the real GPU run stays manual). Every job has a timeout; a new push to a
pull request cancels its running CI. Actions are pinned by commit SHA; the
workflow token is `contents: read`. The release workflow calls this workflow
(`workflow_call`) as its gate. `.github/dependabot.yml` proposes weekly updates
of the base image digest (Python patch releases only), the actions and the
Python locks (not torch/torchvision); a Python update passes CI only after
`scripts/lock.sh`.

## Releasing

A release publishes the diagnostic image
`ghcr.io/alexindacomp/sprut-worker:<version>-diagnostic` and the CUDA smoke image
`ghcr.io/alexindacomp/sprut-worker:<version>-cuda-smoke` (linux/amd64) for the
allowlist of the Sprut clients. The tag is the version: the repository keeps
no other version source (the image version is the build argument `VERSION`).
Every release publishes both, so the diagnostic image also appears again under
the new version, with a new digest, when only the other one changed. An earlier
release stays valid: the allowlist moves to a new digest only when
sprut-contracts adds it.

1. On a commit of `master` that passed CI, push a tag `vMAJOR.MINOR.PATCH`
   (no leading zeros), preferably signed: `git tag -s v0.1.0 -m "sprut-worker
   0.1.0"`, `git push origin v0.1.0`.
2. `.github/workflows/release.yml` refuses any other tag and a tag that is not
   on `master`, then runs all of CI (`ci.yml`) as its gate. For each image of
   its target list (`diagnostic`, `cuda-smoke`) it builds with
   `--platform linux/amd64 --provenance=false --sbom=false` (no attestation,
   so the digest is that of one image manifest, not an index), refuses before
   any push a local image that is not one image manifest, runs the image
   checks, refuses a tag that exists in GHCR already (decided on the
   registry's HTTP status: 404 is new, also for a package that does not exist
   yet; 200 or anything else stops; a released tag never moves), pushes with
   the workflow's `GITHUB_TOKEN` (`packages: write` in this job only), takes
   the digest as the SHA-256 of the manifest the registry serves for the tag
   (`docker buildx imagetools inspect --raw`), checks right away that those
   bytes are one single-platform image manifest, come back the same by digest
   and that the digest is the one the push recorded, removes the local image,
   pulls it back by digest
   and runs the image checks again on it (they include the platform
   `linux/amd64` of the pulled image's config).
3. The job then writes the release record and the allowlist entry
   (`scripts/release_record.py`, which refuses a digest whose manifest bytes
   do not hash to it or are not a single-platform image manifest, i.e. an
   index or attestations; the entry is validated against
   `contracts/schemas/image-allowlist.schema.json` with the contracts' own
   validator; `min_client_version` comes from `MIN_CLIENT_VERSION` in the
   workflow, `0.1.0`) and shows both in the job summary. The last job
   (`contents: write` only there) creates the GitHub release of the tag with
   the assets `release-record-<target>.json` (repository, tag, digest,
   platform, media type, download size = config + layers of the manifest,
   unpacked size = the image's files, source commit, git tag, workflow run,
   Dockerfile target, base image reference, contracts version, the version of
   the diagnostic or CUDA smoke protocol), `allowlist-entry-<target>.json` and
   `SHA256SUMS`.
4. Once, after the first release: make the package public — GitHub →
   Packages → `sprut-worker` → Package settings → Danger Zone → Change
   visibility → Public (the `GITHUB_TOKEN` cannot change it). Clients then pull
   anonymously by digest:
   `docker pull ghcr.io/alexindacomp/sprut-worker@sha256:<digest>`.
5. A client runs the image only after its digest is in the bundled allowlist
   (`registry/image-allowlist.json`), which only a sprut-contracts release
   fills: a pull request there pastes `allowlist-entry-<target>.json`, names
   this release (record, workflow run, source commit) as its provenance and
   needs code-owner review (contracts `docs/images-and-ownership.md` section 2,
   `SECURITY.md`).

**Trust model (accepted risk).** The "tag on `master`" guard runs in the
workflow of the tagged commit, so anyone who can push a tag can change it: it
is advisory. The repository is private on GitHub Free, which offers no tag
ruleset, branch protection or environment protection (direct pushes to
`master` are covered by the same accepted risk). The same tagged workflow
writes the release record, so the record alone proves nothing. The real gate
is the reviewed sprut-contracts release that adds the allowlist entry. Whoever
pastes it checks against GitHub itself, not the record:
`gh run view <run id of workflow_run_url> -R alexindacomp/sprut-worker --json headSha,event,workflowName`
must show `event` `push`, `workflowName` `release` and `headSha` equal to the
record's `source_commit`; that commit is on `master`
(`git merge-base --is-ancestor <commit> origin/master`);
`.github/workflows/release.yml` at that commit is identical to `master`'s
(`git diff --exit-code <commit> origin/master -- .github/workflows/release.yml`);
and the digest pulls anonymously
(`docker pull ghcr.io/alexindacomp/sprut-worker@<digest>`).
Follow-up once the repository is on GitHub Pro or public: a `v*` tag ruleset
and an `environment: release` with a required reviewer on the publish and
release jobs.

If a release fails after the push, the tag cannot be published again: fix the
cause and release the next patch version. The runtime (agent/trainer) image is
published the same way from stage S0, once its run profile is defined in
sprut-contracts: one more entry in the target list of `release.yml`
(`target: runtime`, checked by `scripts/check-image.sh`).
