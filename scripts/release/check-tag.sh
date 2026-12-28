#!/usr/bin/env bash
# Check that a release's tag is "v" and the version of every package, and every
# version of one that another asks for.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: check-tag.sh TAG" >&2
  exit 2
}
tag=$1
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

failed=0
differs() {
  echo "check-tag: the tag is $tag, and $1" >&2
  failed=1
}
check() {
  local found
  found=$(sed -n "s/^(define $2 \"\(.*\)\")\$/\1/p" "$1/info.rkt")
  [ -n "$found" ] && [ "v$found" = "$tag" ] ||
    differs "the $2 in $1/info.rkt is ${found:-missing}"
}
# asked PACKAGE: each package of this repository with the version it asks for.
asked() {
  tr '\n' ' ' <"$1/info.rkt" |
    sed -n -E 's/\("(mlpack[^"]*)"[^()]*#:version +"([^"]*)"/\n\1 \2\n/gp' |
    grep -E '^mlpack[^ ]* [^ ]*$' || true
}
for package in mlpack mlpack-{lib,doc,test,{x86_64,aarch64}-linux,aarch64-macosx}; do
  check "$package" version
  while read -r name version; do
    [ "v$version" = "$tag" ] || differs "$package/info.rkt asks for $name $version"
  done < <(asked "$package")
done
check mlpack-lib native-version
for name in mlpack-{lib,doc}; do
  grep -q "^$name " <(asked mlpack) || differs "mlpack/info.rkt asks for no version of $name"
done
[ "$failed" = 0 ]
echo "check-tag: every version is ${tag#v}"
