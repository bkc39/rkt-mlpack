#!/usr/bin/env bash
# Check that a library built by build-linux.sh or build-macos.sh needs nothing
# that a user's computer may lack, cannot open a network connection, exports
# only its own functions and, given a package, is for its platform.
set -euo pipefail

[ $# -eq 1 ] || [ $# -eq 2 ] || {
  echo "usage: check-library.sh DIRECTORY [PACKAGE]" >&2
  exit 2
}
cd "$1"
package=${2:-}
fail() {
  echo "check-library: $1" >&2
  exit 1
}

if [ "$(uname)" = Darwin ]; then
  library=libmlpackrkt.dylib
  platform=$(lipo -archs "$library" | sed -E 's/^arm64 *$/aarch64/')-macosx
else
  library=libmlpackrkt.so
  machine=$(LC_ALL=C readelf -h "$library" | sed -nE 's/^ *Machine: *//p')
  case $machine in
    *X86-64) platform=x86_64-linux ;;
    AArch64) platform=aarch64-linux ;;
    *) fail "$library is for $machine, which has no package" ;;
  esac
fi
[ -z "$package" ] || [ "$package" = "mlpack-$platform" ] ||
  fail "$library is for $platform, not for $package"

if [ "$(uname)" = Darwin ]; then
  needed=$(otool -L "$library" | awk 'NR > 1 { print $1 }')
  allowed='^(@rpath/libmlpackrkt\.dylib|/usr/lib/.*|/System/Library/.*)$'
  exports=$(nm -gU "$library" | awk '{ print $3 }')
  imports=$(nm -u "$library" | awk '{ print $NF }' | sed 's/^_//')
  prefix=_mlpackrkt_
  codesign --verify "$library"
  macos=$(otool -l "$library" | awk '$1 == "minos" { print $2 }')
  echo "check-library: $library needs macOS $macos"
else
  needed=$(readelf -d -- *.so* | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
  allowed='^(libgomp-mlpackrkt\.so\.1|lib(c|m)\.so\.6|lib(dl|pthread)\.so\.[02]|ld-linux-(x86-64\.so\.2|aarch64\.so\.1))$'
  exports=$(nm -D --defined-only "$library" | awk '{ print $3 }')
  imports=$(nm -D --undefined-only "$library" | awk '{ print $NF }' | sed 's/@.*//')
  prefix=mlpackrkt_
  glibc=$(objdump -T -- *.so* | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -n 1)
  [ "$(printf '%s\n' "$glibc" GLIBC_2.17 | sort -V | tail -n 1)" = GLIBC_2.17 ] ||
    fail "needs $glibc, and 2.17 is the newest allowed"
fi

other=$(grep -vE "$allowed" <<<"$needed" || true)
[ -z "$other" ] || fail "needs $other"
[ -n "$exports" ] || fail "exports nothing"
other=$(grep -v "^$prefix" <<<"$exports" || true)
[ -z "$other" ] || fail "exports $other"
other=$(grep -xE 'socket|connect|bind|listen|accept|getaddrinfo' <<<"$imports" || true)
[ -z "$other" ] || fail "can open a network connection: it imports ${other//$'\n'/ }"
! grep -l /nix/store -- libmlpackrkt.* || fail "names the Nix store"
echo "check-library: $library needs only ${needed//$'\n'/ }"
