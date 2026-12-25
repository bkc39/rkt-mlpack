#!/usr/bin/env bash
# The steps of pkg-build-test.sh that run in the container.
set -euo pipefail

export PLTUSERHOME=/home/root//user PLT_PKG_BUILD_SERVICE=1 CI=true
export PLT_INFO_ALLOW_VARS=';PLT_PKG_BUILD_SERVICE' PLTCOMPILEDROOTS=/home/root//zo:

raco() {
  (cd /home/root/racket && bin/racket -MCR /home/root//zo: -l- raco "$@")
}

case ${1:-} in
  install)
    shift
    sh /racket.sh --in-place --dest /home/root/racket >/dev/null
    # The installer's compiled files are machine-independent, and the server
    # makes the others from them first.
    raco setup --jobs 2 --recompile-only
    raco pkg install --batch --jobs 2 --scope user --auto \
      --catalog https://pkg-build.racket-lang.org/server/built/catalog/ --copy "$@"
    ;;
  test)
    raco test --jobs 2 --drdr --package "$2"
    ;;
  *)
    echo "usage: pkg-build-steps.sh install ARCHIVE PACKAGE... | test PACKAGE" >&2
    exit 2
    ;;
esac
