#!/usr/bin/env bash
# The cases of draft.sh, with a gh that knows one release and records what it is
# asked to create.
set -euo pipefail

scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$scripts/native-sources.sh"
work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT
export work
mkdir "$work"/{archives,bin}
# Nix's sandbox has no /usr/bin/env.
echo "#!$(command -v bash)" >"$work/bin/gh"
cat >>"$work/bin/gh" <<'END'
set -euo pipefail
case "$1 $2" in
  "release view")
    [ "$3 $4 $6" = "v1.1 --json --jq" ] || { echo "release not found" >&2; exit 1; }
    jq "{$5}" "$work/release.json" | jq --raw-output "$7"
    ;;
  "release create") printf '%s\n' "${@:3}" >"$work/created" ;;
esac
END
chmod +x "$work/bin/gh"
for native in "${natives[@]}"; do
  touch "$work/archives/$native.zip"{,.CHECKSUM}
done
url=https://github.com/bkc39/rkt-mlpack/releases/tag/v1.1

# release DRAFT ARCHIVE...: what the release v1.1 is.
release() {
  jq --null-input --arg url "$url" --argjson draft "$1" \
    '{isDraft: $draft, url: $url, assets: [$ARGS.positional[] | {name: ., size: 1}]}' \
    --args "${@:2}" >"$work/release.json"
}
draft() {
  rm -f "$work/created"
  PATH=$work/bin:$PATH bash "$scripts/draft.sh" v1.2 "$1" "$work/archives" 2>&1
}
# drafts NATIVE-RELEASE ARGUMENT...: that v1.2 is drafted with these at the end.
drafts() {
  local said
  said=$(draft "$1") || {
    echo "draft-test: v1.2 with $1 was refused, saying: $said" >&2
    exit 1
  }
  diff "$work/created" <(printf '%s\n' v1.2 --draft --verify-tag --title v1.2 "${@:2}")
}
# refuses NATIVE-RELEASE TEXT: that nothing is drafted, and why.
refuses() {
  local said
  ! said=$(draft "$1") && [ ! -e "$work/created" ] && [[ $said == *"$2"* ]] || {
    echo "draft-test: v1.2 with $1 was not refused with \"$2\", saying: $said" >&2
    exit 1
  }
}

release false
drafts v1.2 "$work"/archives/*
release false "${natives[@]/%/.zip}" "${natives[@]/%/.zip.CHECKSUM}"
drafts v1.1 --notes "The native packages are those of release [v1.1]($url)."
refuses v1.0 "cannot read release v1.0"
refuses "" "no release is named for the native packages"
release true "${natives[@]/%/.zip}"
refuses v1.1 "release v1.1 is not published"
for native in "${natives[@]}"; do
  others=("${natives[@]/#$native/other}")
  release false "${others[@]/%/.zip}" "$native.zip.CHECKSUM"
  refuses v1.1 "release v1.1 has no $native.zip"
done
echo "draft-test: every case passes"
