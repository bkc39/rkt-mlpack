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
bash "$root/scripts/release/check-library.sh" "$built" "$package"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/$package/native-libs" "$archives"
cp "$root/$package"/{*.rkt,NOTICE} "$root/LICENSE" "$work/$package/"
cp "$built"/lib* "$work/$package/native-libs/"
cp -R "$built/licenses" "$work/$package/"
chmod -R u+w "$work"

named=$(grep -o 'licenses/[^ ,]*' "$work/$package/NOTICE" | sort -u)
shipped=$(cd "$work/$package" && find licenses -type f | sort)
[ "$named" = "$shipped" ] || {
  echo "package: NOTICE and licenses/ differ:" >&2
  diff <(echo "$named") <(echo "$shipped") >&2 || true
  exit 1
}
raco pkg create --format zip --dest "$archives" "$work/$package"
ls -l "$archives"
