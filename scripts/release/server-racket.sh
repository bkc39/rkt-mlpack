#!/usr/bin/env bash
# Download the installer of the Racket that the package catalog's build server
# runs. Its log for a package that is on the catalog names the version.
set -euo pipefail

[ $# -eq 1 ] || {
  echo "usage: server-racket.sh INSTALLER" >&2
  exit 2
}
fetch() {
  curl --fail --location --silent --show-error --retry 3 "$@"
}
built=https://pkg-build.racket-lang.org/server/built
log=$(fetch "$built/install/datasets-core.txt" || fetch "$built/fail/datasets-core.txt" || true)
version=$(sed -n 's/^raco setup: version: //p' <<<"$log" | sort -V | tail -n 1)
if [ -z "$version" ]; then
  echo "server-racket: the server's log names no version, so this is the stable release" >&2
  version=$(fetch https://download.racket-lang.org/version.txt |
    sed -n 's/.*(stable "\([^"]*\)").*/\1/p')
fi
[ -n "$version" ] || {
  echo "server-racket: found no version" >&2
  exit 1
}
echo "server-racket: Racket $version"
fetch --output "$1" \
  "https://download.racket-lang.org/installers/$version/racket-$version-x86_64-linux-natipkg-pkg-build-cs.sh"
