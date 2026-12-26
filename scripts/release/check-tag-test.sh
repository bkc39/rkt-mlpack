#!/usr/bin/env bash
# The cases of check-tag.sh, on a copy of the packages' info.rkt files.
set -euo pipefail

# A Git hook's variables would send the commits below to its repository.
unset "${!GIT_@}" GITHUB_OUTPUT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
packages=(mlpack mlpack-{lib,doc,test,{x86_64,aarch64}-linux,aarch64-macosx})
tree=$(mktemp -d)
trap 'rm -rf "${tree:?}"' EXIT
# What the native packages are made from, as check-tag.sh lists it.
sources=(shim flake.lock nix/{ensmallen,mlpack,release-sources,shim}.nix
  scripts/release/{build-linux,build-macos,compile-linux}.sh LICENSE
  mlpack-{{x86_64,aarch64}-linux,aarch64-macosx})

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
# released OLD NEW: a repository with everything released as OLD, and then the
# Racket packages raised to NEW.
released() {
  local package source
  rm -rf "${tree:?}"/* "$tree/.git"
  reset
  echo "*.bak" >"$tree/.gitignore"
  sed -i.bak "s/\"1\.2\"/\"$1\"/g" "$tree"/mlpack*/info.rkt
  mkdir -p "$tree"/{shim/src,nix}
  touch "$tree"/{shim/src/kmeans.cpp,shim/CMakeLists.txt,nix/racket.nix}
  for source in "${sources[@]}"; do
    [ -d "$tree/$source" ] || touch "$tree/$source"
  done
  git -C "$tree" init --quiet --initial-branch main
  commit "everything is $1"
  git -C "$tree" tag "v$1"
  for package in mlpack mlpack-{lib,doc,test}; do
    sed -i.bak -E -e "s/^\(define version .*/(define version \"$2\")/" \
      -e "s/(\(\"mlpack-(lib|doc)\" #:version )\"[^\"]*\"/\1\"$2\"/g" "$tree/$package/info.rkt"
  done
  commit "the Racket packages are $2"
}
commit() {
  git -C "$tree" add --all
  git -C "$tree" -c user.name=test -c user.email=test@example.org commit --quiet --message "$1"
}
# change PATH...: a commit that adds a line to each.
change() {
  local path
  for path in "$@"; do
    mkdir -p "$(dirname "$tree/$path")"
    echo "; changed" >>"$tree/$path"
  done
  commit "changes $*"
}

# The Racket packages alone.
released 1.1 1.2
change mlpack-lib/main.rkt flake.nix nix/racket.nix scripts/release/check-library.sh README.md
expect 0 v1.2 "the Racket packages are 1.2, and the native ones stay at 1.1"
expect 1 1.2 "the version in mlpack/info.rkt is 1.2"
sed -i.bak 's/,native-version/"1.1"/' "$tree/mlpack-lib/info.rkt"
expect 0 v1.2 "the native ones stay at 1.1"

# The native packages' sources are those of their release.
changes=(shim/src/kmeans.cpp mlpack-{x86_64-linux,aarch64-linux,aarch64-macosx}/info.rkt)
for source in "${sources[@]}"; do
  [ -e "$root/$source" ] || {
    echo "check-tag-test: there is no $source, which check-tag.sh compares" >&2
    exit 1
  }
  path=$source
  [ ! -d "$root/$source" ] || path=$source/new/file
  changes+=("$path")
done
for path in "${changes[@]}"; do
  released 1.1 1.2
  change "$path"
  expect 1 v1.2 "the native packages' sources changed after v1.1: $path"
done
listed=$(bash -c "$(sed -n '/^natives=/p; /^native_sources=(/,/^)/p' "$root/scripts/release/check-tag.sh")
  printf '%s\n' \"\${native_sources[@]}\"")
[ "$listed" = "$(printf '%s\n' "${sources[@]}")" ] || {
  echo "check-tag-test: check-tag.sh's native_sources are not the ones tested here:" >&2
  diff <(printf '%s\n' "${sources[@]}") - <<<"$listed" >&2 || true
  exit 1
}
released 1.1 1.2
git -C "$tree" mv shim/CMakeLists.txt CMakeLists.txt
commit "moves a file out of shim"
expect 1 v1.2 "the native packages' sources changed after v1.1: shim/CMakeLists.txt"
released 1.1 1.2
change shim/{1,2,3,4,5,6,7}.cpp
expect 1 v1.2 "after v1.1: shim/1.cpp, shim/2.cpp, shim/3.cpp, shim/4.cpp, shim/5.cpp and 2 more"

# Their release is a tag, not a branch of its name.
released 1.1 1.2
git -C "$tree" tag --delete v1.1 >/dev/null
git -C "$tree" branch v1.1
expect 1 v1.2 "v1.1, the release of its native packages, is not a tag in this checkout"

# Every other mix of versions.
for package in mlpack-{x86_64-linux,aarch64-linux,aarch64-macosx}; do
  released 1.1 1.2
  sed -i.bak 's/^(define version "1.1")/(define version "1.2")/' "$tree/$package/info.rkt"
  expect 1 v1.2 "the version in $package/info.rkt is 1.2, where the native-version in mlpack-lib/info.rkt is 1.1"
  released 1.1 1.2
  sed -i.bak "/\"$package\"/s/,native-version/\"1.2\"/" "$tree/mlpack-lib/info.rkt"
  expect 1 v1.2 "mlpack-lib/info.rkt asks for $package 1.2, where the native-version in mlpack-lib/info.rkt is 1.1"
done
for package in mlpack mlpack-{lib,doc,test}; do
  released 1.1 1.2
  sed -i.bak 's/^(define version "1.2")/(define version "1.1")/' "$tree/$package/info.rkt"
  expect 1 v1.2 "the version in $package/info.rkt is 1.1"
done
for name in mlpack-{lib,doc}; do
  released 1.1 1.2
  sed -i.bak "s/(\"$name\" #:version \"1.2\")/(\"$name\" #:version \"1.1\")/" "$tree/mlpack/info.rkt"
  expect 1 v1.2 "mlpack/info.rkt asks for $name 1.1"
done

# The native packages' release is the older one, by version.
while read -r old new; do
  released "$old" "$new"
  expect 0 "v$new" "the Racket packages are $new, and the native ones stay at $old"
  released "$new" "$old"
  expect 1 "v$old" "the native-version in mlpack-lib/info.rkt is $new"
done <<'END'
1.1 1.2
0.9 0.10
0.2 0.2.1
0.2.9 0.2.10
0.9.1 1.0
END

# The workflow learns which release has the archives, and only of a good tag.
# outputs TAG TEXT: what the script leaves for later steps.
outputs() {
  : >"$tree/output"
  GITHUB_OUTPUT=$tree/output bash "$tree/scripts/release/check-tag.sh" "$1" >/dev/null 2>&1 || true
  [ "$(cat "$tree/output")" = "$2" ] || {
    echo "check-tag-test: $1 should output \"$2\", not: $(cat "$tree/output")" >&2
    exit 1
  }
}
reset
outputs v1.2 "native-release=v1.2"
outputs v1.3 ""
released 1.1 1.2
outputs v1.2 "native-release=v1.1"
change shim/src/kmeans.cpp
outputs v1.2 ""
echo "check-tag-test: every case passes"
