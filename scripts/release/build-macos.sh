#!/usr/bin/env bash
# Build libmlpackrkt.dylib for arm64 macOS, and copy it and the licenses of what
# it contains to a directory.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: build-macos.sh DIRECTORY" >&2
  exit 2
}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=$1
library=$out/libmlpackrkt.dylib
shim=$(nix build --no-link --print-out-paths "$root#shim")
sources=$(nix build --no-link --print-out-paths "$root#release-sources")

mkdir -p "$out/licenses"
install -m 755 "$shim/lib/libmlpackrkt.dylib" "$library"
install_name_tool -id @rpath/libmlpackrkt.dylib "$library"
codesign --force --sign - "$library"
for contained in armadillo cereal ensmallen mlpack; do
  cp -R "$sources/licenses/$contained" "$out/licenses/"
  chmod -R u+w "$out/licenses"
done
