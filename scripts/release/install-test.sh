#!/usr/bin/env bash
# Install every package in a fresh user scope, with the native one from its
# archive, then run the README's example and the tests. Nothing here comes from
# Nix.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: install-test.sh ARCHIVE" >&2
  exit 2
}
archive=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PLTADDONDIR=$(mktemp -d)
export PLTADDONDIR
trap 'rm -rf "$PLTADDONDIR"' EXIT
unset MLPACK_NATIVE_LIB_PATH

raco pkg install --batch --copy --deps search-auto --scope user \
  "$archive" ./mlpack ./mlpack-doc ./mlpack-lib ./mlpack-extras ./mlpack-test
racket nix/docs-check.rkt README.md
raco test --process --timeout 300 --package mlpack-test
