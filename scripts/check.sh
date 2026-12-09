#!/usr/bin/env bash
# The checks of CI (.github/workflows/ci.yml, job checks), runnable locally
# with the same commands. Each tool runs in the dev container (scripts/dev.sh).
#
# Usage: scripts/check.sh [lint|typecheck|test|codegen|all]   (default: all)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dev="$root/scripts/dev.sh"

lint() {
  "$dev" ruff check --quiet
  "$dev" ruff format --check --quiet
}
typecheck() { "$dev" mypy --no-error-summary; }
unit_tests() { "$dev" pytest; }
codegen() { "$root/scripts/gen-proto.sh" --check; }

case "${1:-all}" in
  lint) lint ;;
  typecheck) typecheck ;;
  test) unit_tests ;;
  codegen) codegen ;;
  all) lint; typecheck; unit_tests; codegen ;;
  *) echo "usage: scripts/check.sh [lint|typecheck|test|codegen|all]" >&2; exit 2 ;;
esac
