#!/usr/bin/env bash
# Integration test of the node agent against the real sprut-coordinator
# (tests/integration, pytest marker "integration"). Not part of CI: the
# coordinator repository is private.
#
# Builds a static coordinator binary (CGO_ENABLED=0) from a sprut-coordinator
# working copy with the host Go into a temporary directory outside both
# repositories, then runs `pytest -m integration` in the dev container (as
# scripts/dev.sh does: no network, the repository at /src) with the binary
# mounted read-only and named by SPRUT_COORDINATOR_BIN. The coordinator and the
# agent talk over loopback inside the container. The working copy is only
# read: no VCS stamping, read-only modules.
#
# Usage: scripts/integration.sh [--coordinator <working copy>] [pytest args...]
#   default working copy: $SPRUT_COORDINATOR_SRC, else ../SprutCoordinator
#   Go: $GO, else /usr/local/go/bin/go, else go on PATH (its GOTOOLCHAIN
#   selects the coordinator's toolchain from go.mod)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
coordinator="${SPRUT_COORDINATOR_SRC:-$root/../SprutCoordinator}"
if [[ "${1:-}" == "--coordinator" ]]; then
  if [[ $# -lt 2 ]]; then
    echo "usage: scripts/integration.sh [--coordinator <working copy>] [pytest args...]" >&2
    exit 2
  fi
  coordinator="$2"
  shift 2
fi
if [[ ! -f "$coordinator/cmd/sprut-coordinator/main.go" ]]; then
  echo "no sprut-coordinator working copy at $coordinator" >&2
  exit 2
fi
go="${GO:-}"
if [[ -z "$go" ]]; then
  if [[ -x /usr/local/go/bin/go ]]; then go=/usr/local/go/bin/go; else go="$(command -v go)"; fi
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
commit="$(git -C "$coordinator" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "building sprut-coordinator $commit from $coordinator" >&2
CGO_ENABLED=0 GOFLAGS="-mod=readonly -buildvcs=false" \
  "$go" -C "$coordinator" build -trimpath -o "$work/sprut-coordinator" ./cmd/sprut-coordinator
"$work/sprut-coordinator" version >&2

image="sprut-worker-dev:local"
docker build --quiet --target dev -t "$image" "$root" >/dev/null
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --cap-drop ALL --security-opt no-new-privileges --pids-limit 512 \
  -e SPRUT_COORDINATOR_BIN=/coordinator/sprut-coordinator \
  -v "$work:/coordinator:ro" -v "$root:/src" -w /src "$image" \
  pytest -m integration -rs "$@"
