#!/usr/bin/env bash
# Regenerates the Python code for the Protobuf files of the pinned
# sprut-contracts submodule into src/sprut (package sprut.v1, the proto package
# path, so the absolute imports protoc writes, e.g. "from sprut.v1 import
# registry_pb2", resolve with src/ on the import path). protoc and the plugins
# are the versions pinned in requirements/dev.txt (grpcio-tools, mypy-protobuf),
# run in the dev container (scripts/dev.sh); no global installs.
#
# Output: *_pb2.py (messages), *_pb2_grpc.py (gRPC stubs), *.pyi type stubs for
# both (mypy-protobuf), and src/sprut/__init__.py with CONTRACTS_VERSION, the
# contracts/VERSION the code was generated from.
#
# Every *.proto of contracts/proto must be in sprut/v1 (the only package this
# script writes an __init__.py for); a proto anywhere else fails the run
# instead of being skipped.
#
# Usage: scripts/gen-proto.sh          regenerate src/sprut
#        scripts/gen-proto.sh --check  regenerate and fail if src/sprut changed
#                                      (on the host only: it compares with git)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

case "${1:-}" in
  "" | --check) ;;
  *) echo "usage: scripts/gen-proto.sh [--check]" >&2; exit 2 ;;
esac

if [[ ! -f contracts/proto/sprut/v1/common.proto || ! -f contracts/VERSION ]]; then
  echo "gen-proto: contracts/ is empty; run: git submodule update --init" >&2
  exit 1
fi
version="$(cat contracts/VERSION)"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "gen-proto: contracts/VERSION is not MAJOR.MINOR.PATCH: $version" >&2
  exit 1
fi

others=()
while IFS= read -r -d '' proto; do
  [[ "$(dirname "$proto")" == contracts/proto/sprut/v1 ]] || others+=("$proto")
done < <(find contracts/proto -name '*.proto' -print0)
if [[ ${#others[@]} -gt 0 ]]; then
  echo "gen-proto: protos outside contracts/proto/sprut/v1 are not generated:" >&2
  printf '  %s\n' "${others[@]}" >&2
  echo "gen-proto: extend scripts/gen-proto.sh for the new package" >&2
  exit 1
fi

# Inside the dev container (SPRUT_DEV_CONTAINER, set by its image) the pinned
# tools are on PATH; anywhere else they run through scripts/dev.sh. --check
# compares with the git index, and the dev container has no git.
if [[ -n "${SPRUT_DEV_CONTAINER:-}" ]]; then
  if [[ "${1:-}" == "--check" ]]; then
    echo "gen-proto: --check needs git and runs on the host: scripts/gen-proto.sh --check" >&2
    exit 2
  fi
  run=()
else
  run=("$root/scripts/dev.sh")
fi

out=src/sprut
rm -rf "$out"
mkdir -p "$out/v1"
protos=(contracts/proto/sprut/v1/*.proto)
# grpc_tools.protoc adds the include path of the well-known types itself.
${run[@]+"${run[@]}"} python -m grpc_tools.protoc -I contracts/proto \
  --python_out=src --grpc_python_out=src --mypy_out=quiet:src --mypy_grpc_out=quiet:src \
  "${protos[@]}"

cat > "$out/__init__.py" <<EOF
"""Code generated from sprut-contracts by scripts/gen-proto.sh. DO NOT EDIT."""

from typing import Final

CONTRACTS_VERSION: Final = "$version"
EOF
cat > "$out/v1/__init__.py" <<'EOF'
"""Code generated from sprut-contracts by scripts/gen-proto.sh. DO NOT EDIT."""
EOF

# --check compares the regenerated tree with the git index (in CI: the commit),
# including files that generation added or removed.
if [[ "${1:-}" == "--check" ]]; then
  untracked="$(git ls-files --others --exclude-standard -- "$out")"
  if ! git diff --quiet -- "$out" || [[ -n "$untracked" ]]; then
    echo "gen-proto: $out is out of date; run scripts/gen-proto.sh and commit the result" >&2
    git diff --stat -- "$out" >&2
    [[ -z "$untracked" ]] || echo "new files: $untracked" >&2
    exit 1
  fi
fi
