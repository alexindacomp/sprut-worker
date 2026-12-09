#!/usr/bin/env bash
# Re-resolves the hashed dependency locks inside the pinned Python base image
# (ARG PYTHON_IMAGE of the Dockerfile); nothing is installed on the host.
#
#   requirements/tools.txt    uv, the resolver (from requirements/tools.in)
#   requirements/runtime.txt  [project] dependencies of pyproject.toml: the image
#   requirements/dev.txt      runtime + [dependency-groups] dev, resolved with
#                             runtime.txt as constraints: the dev container, CI
#
# uv itself is installed from requirements/tools.txt with --require-hashes.
# Every lock carries the sha256 of every file PyPI has for each pinned version;
# installs use pip --require-hashes --no-deps --only-binary :all:.
# Needs network access to PyPI (the only index used).
#
# Usage: scripts/lock.sh            keep the current pins where still allowed
#        scripts/lock.sh --upgrade  move every pin to the newest allowed version
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="$(sed -n 's/^ARG PYTHON_IMAGE=//p' "$root/Dockerfile")"
if [[ -z "$image" ]]; then
  echo "lock: ARG PYTHON_IMAGE not found in Dockerfile" >&2
  exit 1
fi

args=()
case "${1:-}" in
  "") ;;
  --upgrade) args=(--upgrade) ;;
  *) echo "usage: scripts/lock.sh [--upgrade]" >&2; exit 2 ;;
esac

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e UV_NO_CACHE=1 \
  -v "$root:/src" -w /src "$image" bash -euo pipefail -c '
    python -m pip install --quiet --disable-pip-version-check --no-cache-dir \
      --require-hashes --no-deps --only-binary :all: --target /tmp/uv \
      -r requirements/tools.txt
    compile=(/tmp/uv/bin/uv pip compile --quiet --generate-hashes --no-build
      --python-version 3.12 --python-platform x86_64-unknown-linux-gnu
      --index-url https://pypi.org/simple --custom-compile-command scripts/lock.sh
      "$@")
    "${compile[@]}" requirements/tools.in -o requirements/tools.txt
    "${compile[@]}" pyproject.toml -o requirements/runtime.txt
    "${compile[@]}" pyproject.toml --group dev -c requirements/runtime.txt \
      -o requirements/dev.txt
  ' lock ${args[@]+"${args[@]}"}
