#!/usr/bin/env bash
# Re-resolves the hashed dependency locks inside the pinned Python base image
# (the FROM ... AS base line of the Dockerfile); nothing is installed on the
# host. CI (job locks) runs it and fails if requirements/ changes, so a
# dependency edited in pyproject.toml without re-locking is caught.
#
#   requirements/tools.txt        uv, the resolver (from requirements/tools.in)
#   requirements/runtime.txt      [project] dependencies of pyproject.toml: the
#                                 image, except torch and torchvision
#   requirements/dev.txt          runtime + [dependency-groups] dev, resolved with
#                                 runtime.txt as constraints: the dev container,
#                                 CI (also without torch and torchvision)
#   requirements/pytorch-cpu.in   generated from pyproject.toml: the exact
#                                 torch/torchvision pins (+cpu) sourced from the
#                                 pytorch-cpu index (tool.uv.sources)
#   requirements/pytorch-cpu.txt  those two packages alone, from the PyTorch CPU
#                                 index; image and dev container install it next
#                                 to runtime.txt / dev.txt
#
# Two indexes, never mixed (no dependency confusion):
# - PyPI (https://pypi.org/simple) is the only index for every package except
#   torch and torchvision. runtime.txt and dev.txt are resolved with it as the
#   default index, and every package in them must be annotated "from" PyPI
#   (checked below).
# - The PyTorch CPU index (https://download.pytorch.org/whl/cpu) is an
#   *explicit* index of pyproject.toml ([[tool.uv.index]] explicit = true): uv
#   uses it only for torch and torchvision (tool.uv.sources), never as a
#   fallback, so a same-named package there can never replace a PyPI package.
#   Their dependencies (filelock, sympy, numpy, pillow, ...) still come from
#   PyPI. pytorch-cpu.txt is compiled with that index as its only index and
#   --no-deps; its pins must be exact +cpu builds.
# The full resolution (torch's dependencies included) happens in runtime.txt
# and dev.txt; --no-emit-package leaves the two PyTorch packages out of them, so
# every install reads each lock from exactly one index (Dockerfile). No lock may
# contain a CUDA package (nvidia-*, cuda-*, triton).
#
# uv itself is installed from requirements/tools.txt with --require-hashes.
# Every lock carries the sha256 of every file the index has for each pinned
# version; installs use pip --require-hashes --no-deps --only-binary :all:.
# Needs network access to PyPI and download.pytorch.org.
#
# Usage: scripts/lock.sh            keep the current pins where still allowed
#        scripts/lock.sh --upgrade  move every pin to the newest allowed version
#                                   (torch/torchvision move only by editing
#                                   their exact pins in pyproject.toml)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="$(sed -n 's/^FROM \([^ ]*@sha256:[0-9a-f]\{64\}\) AS base$/\1/p' "$root/Dockerfile")"
if [[ -z "$image" || "$image" == *$'\n'* ]]; then
  echo "lock: no single digest-pinned 'FROM <image>@sha256:<digest> AS base' in Dockerfile" >&2
  exit 1
fi

args=()
case "${1:-}" in
  "") ;;
  --upgrade) args=(--upgrade) ;;
  *) echo "usage: scripts/lock.sh [--upgrade]" >&2; exit 2 ;;
esac

# Network on (PyPI, download.pytorch.org); otherwise hardened like scripts/dev.sh.
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e UV_NO_CACHE=1 \
  --cap-drop ALL --security-opt no-new-privileges --pids-limit 512 \
  -v "$root:/src" -w /src "$image" bash -euo pipefail -c '
    pypi=https://pypi.org/simple
    pytorch=https://download.pytorch.org/whl/cpu
    python -m pip install --quiet --disable-pip-version-check --no-cache-dir \
      --require-hashes --no-deps --only-binary :all: --target /tmp/uv \
      -r requirements/tools.txt
    common=(/tmp/uv/bin/uv pip compile --quiet --generate-hashes --no-build
      --python-version 3.12 --python-platform x86_64-unknown-linux-gnu
      --custom-compile-command scripts/lock.sh --emit-index-annotation "$@")
    compile=("${common[@]}" --index-url "$pypi")
    no_torch=(--no-emit-package torch --no-emit-package torchvision)
    "${compile[@]}" requirements/tools.in -o requirements/tools.txt
    "${compile[@]}" pyproject.toml "${no_torch[@]}" -o requirements/runtime.txt
    "${compile[@]}" pyproject.toml --group dev -c requirements/runtime.txt \
      "${no_torch[@]}" -o requirements/dev.txt
    python scripts/pytorch_pins.py "$pytorch" requirements/pytorch-cpu.in
    "${common[@]}" --index-url "$pytorch" --no-deps requirements/pytorch-cpu.in \
      -o requirements/pytorch-cpu.txt

    # Every package of a lock comes from that lock'"'"'s index only.
    check() {
      local lock="$1" index="$2" bad
      bad="$(grep -E "^ +# from " "$lock" | grep -vxF "    # from $index" || true)"
      if [[ -n "$bad" ]] || ! grep -q "^    # from " "$lock"; then
        echo "lock: $lock has packages from another index: $bad" >&2
        exit 1
      fi
    }
    check requirements/tools.txt "$pypi"
    check requirements/runtime.txt "$pypi"
    check requirements/dev.txt "$pypi"
    check requirements/pytorch-cpu.txt "$pytorch"
    if grep -qiE "^(nvidia-|cuda-|triton)" requirements/*.txt; then
      echo "lock: a CUDA package is in a lock (the image is CPU-only)" >&2
      exit 1
    fi
  ' lock ${args[@]+"${args[@]}"}
