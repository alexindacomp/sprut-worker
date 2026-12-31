#!/usr/bin/env bash
# The real GPU run of a CUDA smoke image (sprut-contracts
# docs/diagnostic-protocol.md section 7; TC19, TC22), for a PC with an NVIDIA
# GPU, its driver and the NVIDIA Container Toolkit. It runs the image exactly
# as a client does (the cuda_smoke profile of contracts/registry/run-profiles.json,
# --gpus device=<UUID of the first GPU nvidia-smi lists>), judges the run with
# the contracts' reference verdict and prints one table: the verdict and its
# checks, the device facts, the time to the result line, memory.peak and
# pids.peak of the container, the stop time, each next to its limit, and the
# GPU memory seen by nvidia-smi. Exit status 0 only for a pass.
#
# --gpus-all: the WSL2 variant (section 7.2, --gpus all); refused unless
# nvidia-smi lists exactly one GPU.
#
# Needs docker, python3 (standard library only), nvidia-smi and the checked out
# contracts submodule. It installs and changes nothing: it creates one
# container and one volume (sprut-diag-<32 hex>) and removes both. The image
# must be present (docker pull <image> first).
#
# Usage: scripts/cuda-smoke-gpu.sh <image> [--gpus-all]
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || "$1" == -* || ( $# -eq 2 && "$2" != --gpus-all ) ]]; then
  echo "usage: scripts/cuda-smoke-gpu.sh <image> [--gpus-all]" >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -I "$root/scripts/cuda_smoke_check.py" gpu-run "$@"
