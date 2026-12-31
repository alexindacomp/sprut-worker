#!/usr/bin/env bash
# Makes room for the CUDA smoke image on a GitHub-hosted runner, a machine that
# is thrown away after the job: about 14 GB are free on / there, and building
# the image, pushing it and pulling it back needs up to 20 GB (the wheels, the
# unpacked files, the compressed layers). Removes preinstalled toolchains this
# repository never uses and fails early when that is not enough. It refuses to
# run anywhere else.
set -euo pipefail

if [[ "${GITHUB_ACTIONS:-}" != true || "${RUNNER_ENVIRONMENT:-}" != github-hosted ]]; then
  echo "ci-free-disk: only for a GitHub-hosted runner; nothing removed" >&2
  exit 1
fi
needed_gb=20
free_gb() { df --output=avail -BG / | tail -n 1 | tr -dc '0-9'; }

echo "free on / before: $(free_gb) GB"
sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL
echo "free on / after: $(free_gb) GB"
if (($(free_gb) < needed_gb)); then
  echo "::error::less than $needed_gb GB free on /"
  exit 1
fi
