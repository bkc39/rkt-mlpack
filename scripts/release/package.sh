#!/usr/bin/env bash
# Make a platform's package archive out of what its build script left in a
# directory.
set -euo pipefail

[ $# -eq 3 ] || {
  echo "usage: package.sh PACKAGE BUILT-DIRECTORY ARCHIVE-DIRECTORY" >&2
  exit 2
}
package=$1
built=$2
archives=$3
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/$package/native-libs" "$archives"
cp "$root/$package"/*.rkt "$root/LICENSE" "$work/$package/"
cp "$built"/lib* "$work/$package/native-libs/"
cp -R "$built/licenses" "$work/$package/"
chmod -R u+w "$work"
raco pkg create --format zip --dest "$archives" "$work/$package"
ls -l "$archives"
