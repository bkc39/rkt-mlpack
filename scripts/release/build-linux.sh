#!/usr/bin/env bash
# Build libmlpackrkt.so for any Linux with glibc 2.17 or newer on this
# computer's architecture, and copy it and the licenses of what it contains to a
# directory.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: build-linux.sh DIRECTORY" >&2
  exit 2
}
architecture=$(uname -m)
case $architecture in
  x86_64) digest=3462ead9a7152857bb8efd2ddc0014c729be718c531a95c5a949a28b99e5e585 ;;
  aarch64) digest=cbff235f535d4ebe35de292945da6a1d46f2099974d590cb480147d6d65701aa ;;
  *)
    echo "build-linux: no image for $architecture" >&2
    exit 1
    ;;
esac
image=quay.io/pypa/manylinux2014_$architecture:2026.09.30-1@sha256:$digest
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
sources=$(nix build --no-link --print-out-paths "$root#release-sources")

docker run --rm --network none --user "$(id -u):$(id -g)" --env "JOBS=${JOBS:-4}" \
  --volume "$sources:/sources:ro" --volume "$root/shim:/shim:ro" \
  --volume "$root/scripts/release:/scripts:ro" --volume "$out:/out" \
  "$image" bash /scripts/compile-linux.sh
