#!/usr/bin/env bash
# Runs a command in the dev container: the pinned Python base image with the
# hashed dev lock installed (Dockerfile target "dev"), the repository
# bind-mounted at /src, as the calling user, without network. Local runs and CI
# use it alike, so both run the same toolchain; nothing is installed on the host.
#
# Usage: scripts/dev.sh <command> [args...]   e.g. scripts/dev.sh pytest
#
# The dev image is (re)built from the Dockerfile and requirements/dev.txt on
# each call; the layer cache makes that a no-op when neither changed. The build
# is the only step that needs network access (PyPI, hash-checked).
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: scripts/dev.sh <command> [args...]" >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="sprut-worker-dev:local"

docker build --quiet --target dev -t "$image" "$root" >/dev/null
exec docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$root:/src" -w /src "$image" "$@"
