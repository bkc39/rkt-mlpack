#!/usr/bin/env bash
# Check that a release's tag is "v" and the version of every package, and every
# version of one that another asks for. The native packages may stay at an older
# native-version when nothing they are made from has changed since that release.
# $GITHUB_OUTPUT, when set, gets the release that has their archives.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: check-tag.sh TAG" >&2
  exit 2
}
tag=$1
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
. scripts/release/native-sources.sh

failed=0
differs() {
  echo "check-tag: the tag is $tag, and $1" >&2
  failed=1
}
defined() {
  sed -n "s/^(define $2 \"\(.*\)\")\$/\1/p" "$1/info.rkt"
}
# valid VERSION: what Racket's valid-version? says of it.
valid() {
  local version='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]?)((\.(0|[1-9][0-9]{0,2}))?\.[1-9][0-9]{0,2})?$'
  [[ $1 =~ $version ]]
}
# newer A B: whether version A is after version B.
newer() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, x, "."); split(b, y, ".")
    for (i = 1; i <= 4; i++) if (x[i] + 0 != y[i] + 0) exit !(x[i] + 0 > y[i] + 0)
    exit 1
  }'
}

valid "${tag#v}" || differs "${tag#v} is not a version in Racket"
native_version=$(defined mlpack-lib native-version)
native_release=$tag
native_reason=""
if valid "$native_version" && newer "${tag#v}" "$native_version"; then
  native_release=v$native_version
  native_reason=", where the native-version in mlpack-lib/info.rkt is $native_version"
fi

# check PACKAGE NAME TAG [REASON]: that PACKAGE defines NAME as TAG's version.
check() {
  local found
  found=$(defined "$1" "$2")
  [ -n "$found" ] && [ "v$found" = "$3" ] ||
    differs "the $2 in $1/info.rkt is ${found:-missing}${4-}"
}
# asked PACKAGE: each package of this repository that it asks for, with the
# version as it is written, if there is one.
asked() {
  tr '\n' ' ' <"$1/info.rkt" |
    grep -oE '\("mlpack[^"]*"( +#:[a-z]+ +[^ ()]+)+ *\)|"mlpack[^"]*"' |
    sed -E 's/^\(?"([^"]*)"(.*#:version +"?([^ ")]*))?.*/\1 \3/'
}
for package in mlpack mlpack-{lib,extras,doc,test}; do
  check "$package" version "$tag"
  while read -r name version; do
    if [[ " ${natives[*]} " != *" $name "* ]]; then
      [ -z "$version" ] || [ "v$version" = "$tag" ] ||
        differs "$package/info.rkt asks for $name $version"
    elif [ -z "$version" ]; then
      differs "$package/info.rkt asks for no version of $name"
    elif [ "$version" != ,native-version ] && [ "v$version" != "$native_release" ]; then
      differs "$package/info.rkt asks for $name $version$native_reason"
    fi
  done < <(asked "$package")
done
for package in "${natives[@]}"; do
  check "$package" version "$native_release" "$native_reason"
done
check mlpack-lib native-version "$native_release"
for name in mlpack-{lib,extras,doc}; do
  grep -q "^$name ." <(asked mlpack) || differs "mlpack/info.rkt asks for no version of $name"
done
grep -q "^mlpack-lib ." <(asked mlpack-extras) ||
  differs "mlpack-extras/info.rkt asks for no version of mlpack-lib"

if [ "$native_release" = "$tag" ]; then
  summary="every version is ${tag#v}"
elif git rev-parse --quiet --verify "refs/tags/$native_release^{commit}" >/dev/null 2>&1; then
  summary="the Racket packages are ${tag#v}, and the native ones stay at $native_version"
  changed=$(git diff --name-only --no-renames "refs/tags/$native_release" -- "${native_sources[@]}")
  [ -z "$changed" ] ||
    differs "the native packages' sources changed after $native_release: ${changed//$'\n'/ }"
else
  differs "$native_release, the release of its native packages, is not a tag in this checkout"
fi
[ "$failed" = 0 ]
[ -z "${GITHUB_OUTPUT:-}" ] || echo "native-release=$native_release" >>"$GITHUB_OUTPUT"
echo "check-tag: $summary"
