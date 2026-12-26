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
natives=(mlpack-{{x86_64,aarch64}-linux,aarch64-macosx})
# What the native archives are made from, without flake.nix and package.sh.
native_sources=(
  shim
  flake.lock
  nix/{ensmallen,mlpack,release-sources,shim}.nix
  scripts/release/{build-linux,build-macos,compile-linux}.sh
  LICENSE
  "${natives[@]}"
)

failed=0
differs() {
  echo "check-tag: the tag is $tag, and $1" >&2
  failed=1
}
defined() {
  sed -n "s/^(define $2 \"\(.*\)\")\$/\1/p" "$1/info.rkt"
}
# newer A B: whether both are versions, and A is after B.
newer() {
  local version='^[0-9]+(\.[0-9]+){1,3}$'
  [[ $1 =~ $version && $2 =~ $version ]] &&
    awk -v a="$1" -v b="$2" 'BEGIN {
      split(a, x, "."); split(b, y, ".")
      for (i = 1; i <= 4; i++) if (x[i] + 0 != y[i] + 0) exit !(x[i] + 0 > y[i] + 0)
      exit 1
    }'
}

native_version=$(defined mlpack-lib native-version)
native_tag=$tag
because=""
if newer "${tag#v}" "$native_version"; then
  native_tag=v$native_version
  because=", where the native-version in mlpack-lib/info.rkt is $native_version"
fi

# check PACKAGE NAME TAG [REASON]: that PACKAGE defines NAME as TAG's version.
check() {
  local found
  found=$(defined "$1" "$2")
  [ -n "$found" ] && [ "v$found" = "$3" ] ||
    differs "the $2 in $1/info.rkt is ${found:-missing}${4-}"
}
# asked PACKAGE: each package of this repository with the version it asks for.
asked() {
  tr '\n' ' ' <"$1/info.rkt" |
    sed -n -E 's/\("(mlpack[^"]*)"[^()]*#:version +"([^"]*)"/\n\1 \2\n/gp' |
    grep -E '^mlpack[^ ]* [^ ]*$' || true
}
for package in mlpack mlpack-{lib,doc,test}; do
  check "$package" version "$tag"
  while read -r name version; do
    wanted=$tag reason=""
    [[ " ${natives[*]} " != *" $name "* ]] || wanted=$native_tag reason=$because
    [ "v$version" = "$wanted" ] || differs "$package/info.rkt asks for $name $version$reason"
  done < <(asked "$package")
done
for package in "${natives[@]}"; do
  check "$package" version "$native_tag" "$because"
done
check mlpack-lib native-version "$native_tag"
for name in mlpack-{lib,doc}; do
  grep -q "^$name " <(asked mlpack) || differs "mlpack/info.rkt asks for no version of $name"
done

if [ "$native_tag" = "$tag" ]; then
  kind="every version is ${tag#v}"
elif git rev-parse --quiet --verify "refs/tags/$native_tag^{commit}" >/dev/null 2>&1; then
  kind="the Racket packages are ${tag#v}, and the native ones stay at $native_version"
  changed=$(git diff --name-only --no-renames "refs/tags/$native_tag" -- \
    "${native_sources[@]}" | awk '
      NR <= 5 { paths = paths (NR > 1 ? ", " : "") $0 }
      END { if (NR) print paths (NR > 5 ? " and " NR - 5 " more" : "") }')
  [ -z "$changed" ] || differs "the native packages' sources changed after $native_tag: $changed"
else
  differs "$native_tag, the release of its native packages, is not a tag in this checkout"
fi
[ "$failed" = 0 ]
[ -z "${GITHUB_OUTPUT:-}" ] || echo "native-release=$native_tag" >>"$GITHUB_OUTPUT"
echo "check-tag: $kind"
