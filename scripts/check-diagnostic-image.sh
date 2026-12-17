#!/usr/bin/env bash
# The checks of a built diagnostic image (Dockerfile target diagnostic;
# sprut-contracts docs/diagnostic-protocol.md), run by CI's image job and by
# the release workflow before the push and again on the image pulled back by
# digest; runnable locally with the same commands.
#
#   1. the image config (scripts/diagnostic_check.py image-config): user
#      65532:65532, no VOLUME, no HEALTHCHECK, the absolute exec-form
#      ENTRYPOINT, no CMD, WorkingDir, PATH in Env, the labels (none in the
#      Sprut namespace), linux/amd64;
#   2. the filesystem: no pip, no setuid/setgid file, only the diagnostic
#      program (root-owned, no group/other write), /sprut/state 65532:65532
#      0700, no torch/grpc/protobuf, no model weights, the size bound;
#   3. a real smoke test with the exact options of the diagnostic run profile
#      (contracts/registry/run-profiles.json, read by the helper, so a change
#      there that the image no longer meets fails here): a new volume
#      sprut-diag-<32 hex>, a write run and a read run in containers
#      sprut-diag-<32 hex>-write/-read (docker create, then start), each judged
#      by the contracts' reference verdict on the engine's inspect, the logs
#      and a docker stop -t 2 (exit 0 within 2 seconds); then refused
#      arguments (exit 2, nothing on stdout).
#
# Only resources this script created (by id, and the volume it created) are
# removed, also on failure. Needs docker and python3 (standard library only).
#
# Usage: scripts/check-diagnostic-image.sh <image> <version>
#   e.g. docker build --target diagnostic --build-arg VERSION=0.0.0-ci -t sprut-worker-diagnostic:ci .
#        scripts/check-diagnostic-image.sh sprut-worker-diagnostic:ci 0.0.0-ci
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: scripts/check-diagnostic-image.sh <image> <version>" >&2
  exit 2
fi
image="$1"
version="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Bound of docker image inspect .Size (the base image is about 45 MB packed and
# 125 MB unpacked, depending on the image store; the runtime image is over 1 GB).
max_size=$((160 * 1024 * 1024))
package=/usr/local/lib/python3.12/site-packages/sprut_worker
expected_files="__init__.py
_version.py
diagnostic/__init__.py
diagnostic/__main__.py
diagnostic/program.py"

helper() { python3 -I "$root/scripts/diagnostic_check.py" "$@"; }
run() { docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges "$@"; }
find_as_root() { run --user 0:0 --cap-add DAC_READ_SEARCH --entrypoint find "$image_id" "$@"; }
fail() {
  echo "check-diagnostic-image: $1" >&2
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

image_id="$(docker image inspect --format '{{.Id}}' "$image")"
tmp="$(mktemp -d)"
created=()
volume=""
cleanup() {
  local id
  for id in "${created[@]}"; do
    docker rm -f -v "$id" >/dev/null 2>&1 || true
  done
  [[ -z "$volume" ]] || docker volume rm "$volume" >/dev/null 2>&1 || true
  rm -rf "$tmp"
}
trap cleanup EXIT

# 1. Image config.
docker image inspect "$image_id" >"$tmp/image.json"
helper image-config "$version" <"$tmp/image.json"

# 2. Filesystem.
size="$(docker image inspect --format '{{.Size}}' "$image_id")"
((size <= max_size)) || fail "image size $size bytes exceeds $max_size"
echo "ok: image size $size bytes (bound $max_size)"

must_be_empty "no pip, setuptools or wheel" \
  find_as_root /usr/local/bin /usr/local/lib/python3.12/site-packages -mindepth 1 -maxdepth 1 \
  \( -iname 'pip*' -o -iname 'setuptools*' -o -iname 'wheel*' -o -iname 'easy_install*' \) -print

must_be_empty "no setuid/setgid files" \
  find_as_root / -xdev -type f -perm /6000 -print

must_be_empty "$package is root-owned, no group/other write" \
  find_as_root "$package" \( ! -uid 0 -o ! -gid 0 -o \( ! -type l -perm /022 \) \) -print

files="$(find_as_root "$package" -name '*.py' -printf '%P\n' | LC_ALL=C sort)"
[[ "$files" == "$expected_files" ]] || fail "the package holds other sources than the diagnostic program:" "$files"
echo "ok: $package holds only the diagnostic program"

state="$(run --entrypoint stat "$image_id" -c '%u:%g %a %F' /sprut/state)"
[[ "$state" == "65532:65532 700 directory" ]] || fail "/sprut/state is '$state', expected 65532:65532 700 directory"
echo "ok: /sprut/state is a directory 65532:65532 0700"

# As the image user with the image's interpreter flags: nothing of the worker's
# runtime image is importable, and the package reports the build's VERSION.
run --entrypoint /usr/local/bin/python3 "$image_id" -I -c '
import importlib.util, sys
import sprut_worker
found = [n for n in ("torch", "grpc", "google", "sprut", "numpy", "cryptography", "pip")
         if importlib.util.find_spec(n) is not None]
if found or sprut_worker.__version__ != sys.argv[1]:
    sys.exit(f"importable: {found}, version {sprut_worker.__version__}")
' "$version" || fail "the image holds more than the diagnostic program, or the wrong version"
echo "ok: no torch, grpc, protobuf or other worker dependency; version $version"

must_be_empty "no model weight files" \
  find_as_root / -xdev -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.ggml' \
  -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.onnx' \) -print

# 3. Smoke test with the diagnostic run profile.
candidate="sprut-diag-$(helper random-hex 16)"
nonce="$(helper random-hex 32)"
if docker volume inspect "$candidate" >/dev/null 2>&1; then
  fail "volume $candidate exists already; not touched"
fi
helper volume-options >"$tmp/volume-options"
mapfile -d '' -t volume_options <"$tmp/volume-options"
docker volume create "${volume_options[@]}" "$candidate" >/dev/null
volume="$candidate"

# create <mode> [arguments...]: docker create with the profile's options; the
# id goes to $last_id (no subshell, so the cleanup list keeps it).
last_id=""
create() {
  local mode="$1" options
  shift
  helper create-options "$volume" "$mode" >"$tmp/create-options"
  mapfile -d '' -t options <"$tmp/create-options"
  last_id="$(docker create "${options[@]}" "$image_id" "$@")"
  created+=("$last_id")
}

# smoke <mode> [arguments...]: one run as a client does it (section 5), with a
# 2-second stop grace instead of 10 so that the exit within 2 s is checked.
smoke() {
  local mode="$1" dir="$tmp/$1" id deadline
  shift
  mkdir "$dir"
  cp "$tmp/image.json" "$dir/image.json"
  create "$mode" "$@"
  id="$last_id"
  docker container inspect "$id" >"$dir/created.json"
  docker start "$id" >/dev/null
  deadline=$((SECONDS + 60))
  while ((SECONDS < deadline)); do
    docker logs "$id" 2>/dev/null >"$dir/stdout"
    [[ "$(wc -l <"$dir/stdout")" -eq 0 ]] || break
    [[ "$(docker container inspect --format '{{.State.Running}}' "$id")" == true ]] || break
    sleep 0.5
  done
  docker container inspect --format '{{.State.Running}}' "$id" >"$dir/running-before-stop"
  docker stop -t 2 "$id" >/dev/null
  docker container inspect "$id" >"$dir/final.json"
  docker logs "$id" 2>/dev/null >"$dir/stdout"
  docker logs "$id" 2>"$dir/stderr" >/dev/null
  helper verdict "$mode" "$nonce" "$volume" "$dir"
  docker rm -v "$id" >/dev/null
}

smoke write write "$nonce"
smoke read read

# refused <arguments...>: exit status 2 and nothing on stdout.
refused() {
  local id code out
  create read "$@"
  id="$last_id"
  docker start "$id" >/dev/null
  code="$(timeout 60 docker wait "$id")"
  out="$(docker logs "$id" 2>/dev/null)"
  [[ "$code" == 2 && -z "$out" ]] || fail "arguments '$*': exit $code, stdout '$out'"
  docker rm -v "$id" >/dev/null
}
refused
refused write "${nonce^^}"
refused read extra
echo "ok: refused arguments exit 2 with nothing on stdout"
