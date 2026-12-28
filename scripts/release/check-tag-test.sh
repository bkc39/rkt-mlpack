#!/usr/bin/env bash
# The cases of check-tag.sh, on a copy of the packages' info.rkt files.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
packages=(mlpack mlpack-{lib,doc,test,{x86_64,aarch64}-linux,aarch64-macosx})
tree=$(mktemp -d)
trap 'rm -rf "${tree:?}"' EXIT

reset() {
  local package
  mkdir -p "$tree/scripts/release"
  cp "$root/scripts/release/check-tag.sh" "$tree/scripts/release/"
  for package in "${packages[@]}"; do
    mkdir -p "$tree/$package"
    sed -E -e 's/^\(define ((native-)?version) .*/(define \1 "1.2")/' \
      -e 's/(\("mlpack[^"]*" #:version )"[^"]*"/\1"1.2"/g' \
      "$root/$package/info.rkt" >"$tree/$package/info.rkt"
  done
}

# expect STATUS TAG TEXT: what the script exits with and says.
expect() {
  local status=0 said
  said=$(bash "$tree/scripts/release/check-tag.sh" "$2" 2>&1) || status=$?
  [ "$status" = "$1" ] && [[ $said == *"$3"* ]] || {
    echo "check-tag-test: $2 exited $status, not $1 with \"$3\", saying: $said" >&2
    exit 1
  }
}

reset
expect 0 v1.2 "every version is 1.2"
for tag in v1.3 v1.2.1 v1.20 v1 1.2 v ""; do
  expect 1 "$tag" "the version in mlpack/info.rkt is 1.2"
done

for package in "${packages[@]}"; do
  reset
  sed -i.bak 's/^(define version "1.2")/(define version "1.3")/' "$tree/$package/info.rkt"
  expect 1 v1.2 "the version in $package/info.rkt is 1.3"
  reset
  sed -i.bak '/^(define version /d' "$tree/$package/info.rkt"
  expect 1 v1.2 "the version in $package/info.rkt is missing"
  expect 1 v "the version in $package/info.rkt is missing"
done

reset
sed -i.bak 's/^(define native-version "1.2")/(define native-version "1.1")/' "$tree/mlpack-lib/info.rkt"
expect 1 v1.2 "the native-version in mlpack-lib/info.rkt is 1.1"
reset
sed -i.bak '/^(define native-version /d' "$tree/mlpack-lib/info.rkt"
expect 1 v1.2 "the native-version in mlpack-lib/info.rkt is missing"

for name in mlpack-lib mlpack-doc; do
  reset
  sed -i.bak "s/(\"$name\" #:version \"1.2\")/(\"$name\" #:version \"1.1\")/" "$tree/mlpack/info.rkt"
  expect 1 v1.2 "mlpack/info.rkt asks for $name 1.1"
  reset
  sed -i.bak "s/(\"$name\" #:version \"1.2\")/\"$name\"/" "$tree/mlpack/info.rkt"
  expect 1 v1.2 "mlpack/info.rkt asks for no version of $name"
done
for package in mlpack-{doc,test}; do
  reset
  sed -i.bak 's/"mlpack-lib"/("mlpack-lib"\n  #:version "1.1")/' "$tree/$package/info.rkt"
  expect 1 v1.2 "$package/info.rkt asks for mlpack-lib 1.1"
done
for name in mlpack-{x86_64-linux,aarch64-linux,aarch64-macosx}; do
  reset
  sed -i.bak "/\"$name\"/s/,native-version/\"1.1\"/" "$tree/mlpack-lib/info.rkt"
  expect 1 v1.2 "mlpack-lib/info.rkt asks for $name 1.1"
done
echo "check-tag-test: every case passes"
