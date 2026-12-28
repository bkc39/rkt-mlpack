#!/usr/bin/env bash
# The cases of check-tag.sh, on a copy of the packages' info.rkt files.
set -euo pipefail

# A Git hook's variables would send the commits below to its repository.
unset "${!GIT_@}" GITHUB_OUTPUT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
. "$root/scripts/release/native-sources.sh"
racket_packages=(mlpack mlpack-{lib,extras,doc,test})
packages=("${racket_packages[@]}" "${natives[@]}")
tree=$(mktemp -d)
trap 'rm -rf "${tree:?}"' EXIT

# set_version PACKAGE OLD NEW
set_version() {
  sed -i.bak "s/^(define version \"$2\")/(define version \"$3\")/" "$tree/$1/info.rkt"
}
set_native_version() {
  sed -i.bak "s/^(define native-version .*/(define native-version \"$1\")/" "$tree/mlpack-lib/info.rkt"
}
# ask PACKAGE NAME OLD NEW: the version of NAME that PACKAGE asks for.
ask() {
  sed -i.bak "s/(\"$2\" #:version \"$3\")/(\"$2\" #:version \"$4\")/" "$tree/$1/info.rkt"
}
# pin NAME TEXT: what mlpack-lib has after the native package NAME's platform.
pin() {
  sed -i.bak "/\"$1\"/s/ #:version ,native-version/$2/" "$tree/mlpack-lib/info.rkt"
}
# everything VERSION: a tree whose every version is that one.
everything() {
  local package
  rm -rf "${tree:?}"/* "$tree/.git"
  mkdir -p "$tree/scripts/release"
  cp "$root"/scripts/release/{check-tag,native-sources}.sh "$tree/scripts/release/"
  for package in "${packages[@]}"; do
    mkdir -p "$tree/$package"
    sed -E -e "s/^\(define ((native-)?version) .*/(define \1 \"$1\")/" \
      -e "s/(\(\"mlpack[^\"]*\" #:version )\"[^\"]*\"/\1\"$1\"/g" \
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

everything 1.2
expect 0 v1.2 "every version is 1.2"
for tag in v1.3 v1.2.1 v1.20 v1 1.2 v ""; do
  expect 1 "$tag" "the version in mlpack/info.rkt is 1.2"
done

for package in "${packages[@]}"; do
  everything 1.2
  set_version "$package" 1.2 1.3
  expect 1 v1.2 "the version in $package/info.rkt is 1.3"
  everything 1.2
  sed -i.bak '/^(define version /d' "$tree/$package/info.rkt"
  expect 1 v1.2 "the version in $package/info.rkt is missing"
  expect 1 v "the version in $package/info.rkt is missing"
done

everything 1.2
set_native_version 1.1
expect 1 v1.2 "the native-version in mlpack-lib/info.rkt is 1.1"
everything 1.2
sed -i.bak '/^(define native-version /d' "$tree/mlpack-lib/info.rkt"
expect 1 v1.2 "the native-version in mlpack-lib/info.rkt is missing"

for name in mlpack-{lib,extras,doc}; do
  everything 1.2
  ask mlpack "$name" 1.2 1.1
  expect 1 v1.2 "mlpack/info.rkt asks for $name 1.1"
  everything 1.2
  sed -i.bak "s/(\"$name\" #:version \"1.2\")/\"$name\"/" "$tree/mlpack/info.rkt"
  expect 1 v1.2 "mlpack/info.rkt asks for no version of $name"
done
for package in mlpack-{doc,test}; do
  everything 1.2
  sed -i.bak 's/"mlpack-lib"/("mlpack-lib"\n  #:version "1.1")/' "$tree/$package/info.rkt"
  expect 1 v1.2 "$package/info.rkt asks for mlpack-lib 1.1"
done
everything 1.2
ask mlpack-extras mlpack-lib 1.2 1.1
expect 1 v1.2 "mlpack-extras/info.rkt asks for mlpack-lib 1.1"
everything 1.2
sed -i.bak 's/("mlpack-lib" #:version "1.2")/"mlpack-lib"/' "$tree/mlpack-extras/info.rkt"
expect 1 v1.2 "mlpack-extras/info.rkt asks for no version of mlpack-lib"
for name in "${natives[@]}"; do
  everything 1.2
  pin "$name" ' #:version "1.1"'
  expect 1 v1.2 "mlpack-lib/info.rkt asks for $name 1.1"
done

# released OLD NEW: a repository with everything released as OLD, and then the
# Racket packages raised to NEW.
released() {
  local package source
  everything "$1"
  echo "*.bak" >"$tree/.gitignore"
  mkdir -p "$tree"/{shim/src,nix}
  echo "kmeans" >"$tree/shim/src/kmeans.cpp"
  echo "cmake" >"$tree/shim/CMakeLists.txt"
  for source in "${native_sources[@]}"; do
    [ -d "$tree/$source" ] || touch "$tree/$source"
  done
  git -C "$tree" init --quiet --initial-branch main
  commit "everything is $1"
  git -C "$tree" tag "v$1"
  for package in "${racket_packages[@]}"; do
    set_version "$package" "$1" "$2"
  done
  for package in mlpack-{lib,extras,doc}; do
    ask mlpack "$package" "$1" "$2"
  done
  ask mlpack-extras mlpack-lib "$1" "$2"
  commit "the Racket packages are $2"
}
commit() {
  git -C "$tree" -c core.excludesFile=/dev/null add --all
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
change mlpack-lib/main.rkt scripts/release/check-library.sh README.md
expect 0 v1.2 "the Racket packages are 1.2, and the native ones stay at 1.1"
expect 1 1.2 "the version in mlpack/info.rkt is 1.2"
released 1.1 1.2
change mlpack-extras/mlpack/extras.rkt
expect 0 v1.2 "the Racket packages are 1.2, and the native ones stay at 1.1"
for name in "${natives[@]}"; do
  pin "$name" ' #:version "1.1"'
done
expect 0 v1.2 "the native ones stay at 1.1"

# The native packages' sources are those of their release.
for source in "${native_sources[@]}"; do
  [ -e "$root/$source" ] || {
    echo "check-tag-test: there is no $source, which check-tag.sh compares" >&2
    exit 1
  }
  path=$source
  [ ! -d "$root/$source" ] || path=$source/new/file
  released 1.1 1.2
  change "$path"
  expect 1 v1.2 "the native packages' sources changed after v1.1: $path"
done
# Written out, so that a source missing from the list is missed here.
changed=(
  LICENSE
  flake.lock
  flake.nix
  mlpack-aarch64-linux/NOTICE
  mlpack-aarch64-macosx/NOTICE
  mlpack-x86_64-linux/NOTICE
  nix/armadillo.nix
  scripts/release/build-linux.sh
  scripts/release/build-macos.sh
  scripts/release/compile-linux.sh
  scripts/release/package.sh
  shim/tests/test_kmeans.cpp
)
released 1.1 1.2
change "${changed[@]}"
expect 1 v1.2 "the native packages' sources changed after v1.1: ${changed[*]}"
released 1.1 1.2
git -C "$tree" mv shim/CMakeLists.txt shim/moved.txt
commit "moves a file of shim"
expect 1 v1.2 "after v1.1: shim/CMakeLists.txt shim/moved.txt"

# Their release is a tag, not a branch of its name.
released 1.1 1.2
git -C "$tree" tag --delete v1.1 >/dev/null
git -C "$tree" branch v1.1
expect 1 v1.2 "v1.1, the release of its native packages, is not a tag in this checkout"

# Every other mix of versions.
stays="where the native-version in mlpack-lib/info.rkt is 1.1"
for name in "${natives[@]}"; do
  released 1.1 1.2
  set_version "$name" 1.1 1.2
  expect 1 v1.2 "the version in $name/info.rkt is 1.2, $stays"
  released 1.1 1.2
  pin "$name" ' #:version "1.2"'
  expect 1 v1.2 "mlpack-lib/info.rkt asks for $name 1.2, $stays"
  released 1.1 1.2
  pin "$name" ' #:version ,version'
  expect 1 v1.2 "mlpack-lib/info.rkt asks for $name ,version, $stays"
  released 1.1 1.2
  pin "$name" ''
  expect 1 v1.2 "mlpack-lib/info.rkt asks for no version of $name"
done
for package in "${racket_packages[@]}"; do
  released 1.1 1.2
  set_version "$package" 1.2 1.1
  expect 1 v1.2 "the version in $package/info.rkt is 1.1"
done
for name in mlpack-{lib,extras,doc}; do
  released 1.1 1.2
  ask mlpack "$name" 1.2 1.1
  expect 1 v1.2 "mlpack/info.rkt asks for $name 1.1"
done
released 1.1 1.2
ask mlpack-extras mlpack-lib 1.2 1.1
expect 1 v1.2 "mlpack-extras/info.rkt asks for mlpack-lib 1.1"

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
0.2 0.2.0.1
0.2.1 0.2.1.1
0.99.999.998 0.99.999.999
0.9.1 1.0
END

# A version is one that Racket takes.
for version in 0.03 0.02.1 0.2.0 0.2.1.0 0.100 0.2.1000 0.2.1.1.1 0.3rc1 00.3 3; do
  everything "$version"
  expect 1 "v$version" "$version is not a version in Racket"
  released 0.2 "$version"
  expect 1 "v$version" "$version is not a version in Racket"
done
released 0.2.0 0.2
expect 1 v0.2 "the native-version in mlpack-lib/info.rkt is 0.2.0"
released 0.02 0.3
expect 1 v0.3 "the native-version in mlpack-lib/info.rkt is 0.02"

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
everything 1.2
outputs v1.2 "native-release=v1.2"
outputs v1.3 ""
released 1.1 1.2
outputs v1.2 "native-release=v1.1"
change mlpack-extras/mlpack/extras.rkt
outputs v1.2 "native-release=v1.1"
echo "; not committed" >>"$tree/shim/src/kmeans.cpp"
outputs v1.2 ""

# A comparison that fails is not one that finds nothing.
released 1.1 1.2
mkdir "$tree/bin"
cat >"$tree/bin/git" <<END
#!$(command -v bash)
[ "\$1" != diff ] || { echo "no diff today" >&2; exit 3; }
exec "$(command -v git)" "\$@"
END
chmod +x "$tree/bin/git"
PATH=$tree/bin:$PATH expect 3 v1.2 "no diff today"
PATH=$tree/bin:$PATH outputs v1.2 ""
echo "check-tag-test: every case passes"
