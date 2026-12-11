#!/usr/bin/env bash
# The checks of CI's image job (.github/workflows/ci.yml) on a built worker
# image, runnable locally with the same commands. Every container runs without
# network and capabilities; the filesystem checks run find as root with
# CAP_DAC_READ_SEARCH only, so no directory is hidden from them; the import
# check runs as the image's own user.
#
# Usage: scripts/check-image.sh <image> <version>
#   e.g. docker build --build-arg VERSION=0.0.0-ci -t sprut-worker:ci .
#        scripts/check-image.sh sprut-worker:ci 0.0.0-ci
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: scripts/check-image.sh <image> <version>" >&2
  exit 2
fi
image="$1"
version="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Files larger than 50 MiB anywhere in the image must be listed here: a weight
# file under an unknown extension still fails the size check. Update the list
# when a torch upgrade grows or adds a library.
large_allowed=(
  /opt/sprut-worker/lib/torch/lib/libtorch_cpu.so
)

run() { docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges "$@"; }
find_as_root() { run --user 0:0 --cap-add DAC_READ_SEARCH --entrypoint find "$image" "$@"; }
fail() {
  echo "check-image: $1" >&2
  [[ -z "${2:-}" ]] || printf '%s\n' "$2" >&2
  exit 1
}
must_be_empty() {
  local what="$1" found
  shift
  found="$("$@")"
  [[ -z "$found" ]] || fail "$what" "$found"
  echo "ok: $what"
}

user="$(docker image inspect --format '{{.Config.User}}' "$image")"
[[ "$user" == "65532:65532" ]] || fail "image user is '$user', expected 65532:65532"
echo "ok: runs as 65532:65532"

out="$(run "$image" version)"
expected="$(printf 'sprut-worker %s\nsprut-contracts %s' "$version" "$(cat "$root/contracts/VERSION")")"
[[ "$out" == "$expected" ]] || fail "version output differs; expected:" "$expected"$'\ngot:\n'"$out"
echo "ok: version reports $version and contracts/VERSION offline"

# The generated gRPC stubs and messages, grpc, protobuf and torch import in the
# image (version imports none of them); the requirements of every installed
# distribution are checked by pip check at build time (Dockerfile, stage deps).
run --entrypoint python3 "$image" -c '
import importlib, pkgutil
import grpc, google.protobuf, torch
import sprut.v1, sprut.v1.common_pb2, sprut.v1.registry_pb2_grpc
names = [m.name for m in pkgutil.iter_modules(sprut.v1.__path__, "sprut.v1.")]
assert any(n.endswith("_pb2_grpc") for n in names), names
for name in names:
    importlib.import_module(name)
'
echo "ok: generated sprut.v1 modules, grpc, protobuf and torch import"

must_be_empty "no pip, setuptools or wheel outside /opt/sprut-worker/lib" \
  find_as_root /usr/local/bin /usr/local/lib/python3.12/site-packages -mindepth 1 -maxdepth 1 \
  \( -iname 'pip*' -o -iname 'setuptools*' -o -iname 'wheel*' -o -iname 'easy_install*' \) -print

must_be_empty "/opt/sprut-worker is root-owned, no group/other write" \
  find_as_root /opt/sprut-worker \( ! -uid 0 -o ! -gid 0 -o \( ! -type l -perm /022 \) \) -print

must_be_empty "no setuid/setgid files" \
  find_as_root / -xdev -type f -perm /6000 -print

# No model weights in the image (invariant: no model in the installer).
must_be_empty "no model weight files" \
  find_as_root / -xdev -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.ggml' \
  -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.onnx' \) -print

large="$(find_as_root / -xdev -type f -size +50M -print)"
unexpected="$(printf '%s\n' "$large" | grep -vxF -f <(printf '%s\n' "${large_allowed[@]}") || true)"
[[ -z "$unexpected" ]] || fail "files over 50 MiB not in large_allowed:" "$unexpected"
echo "ok: no unexpected file over 50 MiB"
