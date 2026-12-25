#!/usr/bin/env bash
# Check that a release's tag is "v" and the version of every package, and the
# version of the native package that mlpack-lib asks for.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: check-tag.sh TAG" >&2
  exit 2
}
tag=$1
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

failed=0
check() {
  local found
  found=$(sed -n "s/^(define $2 \"\(.*\)\")\$/\1/p" "$1/info.rkt")
  [ -n "$found" ] && [ "v$found" = "$tag" ] || {
    echo "check-tag: the tag is $tag, and the $2 in $1/info.rkt is ${found:-missing}" >&2
    failed=1
  }
}
for package in mlpack mlpack-{lib,doc,test,x86_64-linux,aarch64-macosx}; do
  check "$package" version
done
check mlpack-lib native-version
[ "$failed" = 0 ]
echo "check-tag: every version is ${tag#v}"
