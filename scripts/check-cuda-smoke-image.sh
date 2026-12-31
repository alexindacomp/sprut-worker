#!/usr/bin/env bash
# The checks of a built CUDA smoke image (Dockerfile target cuda-smoke;
# sprut-contracts docs/diagnostic-protocol.md section 7) that need no GPU, run
# by CI's cuda-smoke-image job and by the release workflow before the push and
# again on the image pulled back by digest; runnable locally with the same
# commands. The run on a real GPU is scripts/cuda-smoke-gpu.sh.
#
#   1. the image config (scripts/cuda_smoke_check.py image-config): as for the
#      diagnostic image, and no NVIDIA_* variable in Env;
#   2. the filesystem: no pip, no setuid/setgid file, only the smoke program of
#      the worker's code, everything in site-packages root-owned without
#      group/other write, /sprut/state 65532:65532 0700, no grpc/protobuf, no
#      model weights, no unexpected file over 50 MiB, the size bound;
#   3. as the image user under the limits of the cuda_smoke profile: torch
#      imports, is the CUDA build of requirements/pytorch-cuda.txt and sees no
#      GPU; every shared library of torch but the driver's resolves; the train step and the
#      check product run (on the CPU: the files the build removed are not
#      needed by them);
#   4. a real run with the exact options of the cuda_smoke profile except
#      --gpus: the result line, the marker and the graceful stop are judged by
#      the contracts' reference verdict, which must be cuda_device_failed; its
#      time, memory and pids are printed;
#   5. refused arguments (exit 2, nothing on stdout).
#
# Only what this script created is removed. Needs docker and python3 (standard
# library only).
#
# Usage: scripts/check-cuda-smoke-image.sh <image> <version>
#   e.g. docker build --target cuda-smoke --build-arg VERSION=0.0.0-ci -t sprut-worker-cuda-smoke:ci .
#        scripts/check-cuda-smoke-image.sh sprut-worker-cuda-smoke:ci 0.0.0-ci
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: scripts/check-cuda-smoke-image.sh <image> <version>" >&2
  exit 2
fi
image="$1"
version="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Bound of the sum of the image's files (the same with either image store).
max_size=$((4900 * 1024 * 1024))
site=/usr/local/lib/python3.12/site-packages
expected_files="__init__.py
_version.py
cuda_smoke/__init__.py
cuda_smoke/__main__.py
cuda_smoke/program.py
diagnostic/__init__.py
diagnostic/program.py"
# Files over 50 MiB (patterns below $site): a weight file under an unknown
# extension still fails. Update the list when a torch or CUDA upgrade grows or
# adds a library.
large_allowed='torch/lib/libtorch_(cuda|cpu)\.so
nvidia/cu[0-9]+/lib/lib(cublas|cublasLt|cufft|curand|cusolver|cusolverMg|cusparse|nvJitLink|nvrtc(\.alt)?)\.so\.[0-9]+
nvidia/cudnn/lib/libcudnn_(adv|engines_precompiled|engines_tensor_ir|ext|graph|heuristic)\.so\.[0-9]+
nvidia/cusparselt/lib/libcusparseLt\.so\.[0-9]+
nvidia/nccl/lib/libnccl\.so\.[0-9]+'

helper() { python3 -I "$root/scripts/cuda_smoke_check.py" "$@"; }
run() { docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges "$@"; }
find_as_root() { run --user 0:0 --cap-add DAC_READ_SEARCH --entrypoint find "$image_id" "$@"; }
fail() {
  echo "check-cuda-smoke-image: $1" >&2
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

# 1. Image config.
docker image inspect "$image_id" | helper image-config "$version"

# 2. Filesystem.
size="$(find_as_root / -xdev -type f -printf '%s\n' | awk '{ s += $1 } END { printf "%d\n", s }')"
((size > 0 && size <= max_size)) || fail "the files of the image hold $size bytes, bound $max_size"
echo "ok: the files of the image hold $size bytes (bound $max_size)"

# setuptools is a locked dependency of torch.
must_be_empty "no pip or wheel" \
  find_as_root /usr/local/bin "$site" -mindepth 1 -maxdepth 1 \
  \( -iname 'pip*' -o -iname 'wheel*' -o -iname 'easy_install*' \) -print

must_be_empty "no setuid/setgid files" \
  find_as_root / -xdev -type f -perm /6000 -print

must_be_empty "$site is root-owned, no group/other write" \
  find_as_root "$site" \( ! -uid 0 -o ! -gid 0 -o \( ! -type l -perm /022 \) \) -print

must_be_empty "no .pth file in $site" \
  find_as_root "$site" -maxdepth 1 -name '*.pth' -print

files="$(find_as_root "$site/sprut_worker" -name '*.py' -printf '%P\n' | LC_ALL=C sort)"
[[ "$files" == "$expected_files" ]] || fail "sprut_worker holds other sources than the smoke program:" "$files"
echo "ok: $site/sprut_worker holds only the smoke program"

state="$(run --entrypoint stat "$image_id" -c '%u:%g %a %F' /sprut/state)"
[[ "$state" == "65532:65532 700 directory" ]] || fail "/sprut/state is '$state', expected 65532:65532 700 directory"
echo "ok: /sprut/state is a directory 65532:65532 0700"

must_be_empty "no model weight files" \
  find_as_root / -xdev -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.ggml' \
  -o -name '*.pt' -o -name '*.pth' -o -name '*.ptl' -o -name '*.ckpt' -o -name '*.onnx' \) -print

large="$(find_as_root / -xdev -type f -size +50M -print)"
unexpected="$(grep -vE "^$site/(${large_allowed//$'\n'/|})\$" <<<"$large" || true)"
[[ -z "$unexpected" ]] || fail "files over 50 MiB not in large_allowed:" "$unexpected"
echo "ok: no unexpected file over 50 MiB"

# 3. torch under the limits of the profile (docker run with a check command).
limits=()
while IFS= read -r -d '' option; do limits+=("$option"); done < <(helper limit-options)
((${#limits[@]} > 0)) || fail "no options from the cuda_smoke profile"
in_profile() { docker run --rm "${limits[@]}" "$@"; }

torch="$(sed -n 's/^torch==\([^ ]*\) .*/\1/p' "$root/requirements/pytorch-cuda.txt")"
in_profile --entrypoint /usr/local/bin/python3 "$image_id" -I -W ignore -c '
import importlib.util, sys
from sprut_worker import __version__
from sprut_worker.cuda_smoke import program
found = [n for n in ("grpc", "google", "sprut", "numpy", "cryptography", "pip", "torchvision")
         if importlib.util.find_spec(n) is not None]
if found or __version__ != sys.argv[1]:
    sys.exit(f"importable: {found}, version {__version__}")
torch = program.load_torch()
want = sys.argv[2]
variant = want.partition("+cu")[2]
got = (torch.__version__, torch.version.cuda, torch.cuda.is_available())
if got != (want, f"{variant[:-1]}.{variant[-1]}", False):
    sys.exit(f"torch, CUDA, is_available: {got}, expected torch {want} without a GPU")
threads = (torch.get_num_threads(), torch.get_num_interop_threads())
if threads != (program.CPU_THREADS, 1):
    sys.exit(f"torch threads: {threads}")
step = program.check_train_step(torch, "cpu")
product = program.check_compute(torch, "cpu", "0" * 64)
if not (step.ok and product.ok):
    sys.exit(f"on the CPU: {step}, {product}")
' "$version" "$torch" || fail "torch does not run in the image as expected"
echo "ok: torch $torch imports under the profile limits, no GPU visible; no other worker dependency; version $version"

# libcuda.so.1 belongs to the driver: the NVIDIA Container Toolkit mounts it into a GPU container.
must_be_empty "every shared library of torch resolves (but the driver's libcuda.so.1)" \
  in_profile --entrypoint /bin/sh "$image_id" -c "
    test -f $site/torch/lib/libtorch_cuda.so || echo 'no libtorch_cuda.so'
    for lib in $site/torch/lib/*.so $site/torch/_C*.so; do ldd \$lib | grep 'not found' | grep -v 'libcuda\.so\.1 ' && echo \"  in \$lib\"; done; true"

# 4. The smoke run without a GPU.
helper no-gpu-run "$image_id"

# 5. Refused arguments.
nonce="$(printf 'ab%.0s' {1..32})"
refused() {
  local code=0 out
  out="$(in_profile "$image_id" "$@" 2>/dev/null)" || code=$?
  [[ "$code" == 2 && -z "$out" ]] || fail "arguments '$*': exit $code, stdout '$out'"
}
refused
refused cuda
refused cuda "${nonce^^}"
refused cuda "$nonce" extra
refused write "$nonce"
echo "ok: refused arguments exit 2 with nothing on stdout"
