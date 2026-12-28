#!/usr/bin/env bash
# Install and test the packages as the package catalog's build server does
# (pkg-build.racket-lang.org), in its image, with the native package from its
# archive. The packages' sources are those of the last commit.
set -euo pipefail

[ $# -eq 2 ] || {
  echo "usage: pkg-build-test.sh ARCHIVE RACKET-INSTALLER" >&2
  exit 2
}
absolute() {
  echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
}
archive=$(absolute "$1")
installer=$(absolute "$2")
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
packages=(mlpack-lib mlpack-extras mlpack-doc mlpack-test mlpack)
name=${PKG_BUILD_NAME:-mlpack-pkg-build}-$$

sources=$(mktemp -d)
cleanup() {
  rm -rf "${sources:?}"
  docker volume rm --force "$name" >/dev/null
}
trap cleanup EXIT
docker volume create "$name" >/dev/null
chmod 755 "$sources"
git -C "$root" archive HEAD "${packages[@]}" | tar -x -C "$sources"

in_image() {
  docker run --rm --init --name "$name" --entrypoint /bin/bash \
    --volume "$name:/home/root" --volume "$sources:/sources:ro" \
    --volume "$installer:/racket.sh:ro" \
    --volume "$archive:/$(basename "$archive"):ro" \
    --volume "$root/scripts/release/pkg-build-steps.sh:/steps.sh:ro" \
    "$@"
}
image=racket/pkg-build:deps-x86_64
in_image "$image" /steps.sh install "/$(basename "$archive")" "${packages[@]/#//sources/}"

failed=()
for package in "${packages[@]}"; do
  in_image --network none "$image" /steps.sh test "$package" || failed+=("$package")
done
[ ${#failed[@]} = 0 ] || {
  echo "pkg-build-test: the tests fail for ${failed[*]}" >&2
  exit 1
}
echo "pkg-build-test: the tests pass for ${packages[*]}"
