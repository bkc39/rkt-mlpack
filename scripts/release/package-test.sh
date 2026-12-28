#!/usr/bin/env bash
# package.sh refuses a Linux library that is for another platform than its package.
set -euo pipefail

scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT

# expect PACKAGE MACHINE TEXT: what package.sh says of an ELF header for MACHINE.
expect() {
  local said
  printf '\x7fELF\2\1\1\0\0\0\0\0\0\0\0\0\3\0%b\0' "$2" >"$work/libmlpackrkt.so"
  truncate -s 64 "$work/libmlpackrkt.so"
  said=$(bash "$scripts/package.sh" "$1" "$work" "$work/archives" 2>&1) || true
  [ "$(grep -o 'is for .*' <<<"$said" || true)" = "$3" ] || {
    echo "package-test: $1 should give \"$3\", but: $said" >&2
    exit 1
  }
}

x86_64='\x3e' aarch64='\xb7' riscv='\xf3'
expect mlpack-x86_64-linux "$aarch64" "is for aarch64-linux, not for mlpack-x86_64-linux"
expect mlpack-aarch64-linux "$x86_64" "is for x86_64-linux, not for mlpack-aarch64-linux"
expect mlpack-x86_64-linux "$riscv" "is for RISC-V, which has no package"
expect mlpack-x86_64-linux "$x86_64" ""
expect mlpack-aarch64-linux "$aarch64" ""
echo "package-test: every case passes"
