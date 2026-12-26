#!/usr/bin/env bash
# Draft TAG's GitHub release with the archives of the native packages or, when
# NATIVE-RELEASE is another one, with a link to it: that one must have them.
set -euo pipefail

[ $# -eq 3 ] || {
  echo "usage: draft.sh TAG NATIVE-RELEASE ARCHIVE-DIRECTORY" >&2
  exit 2
}
tag=$1
native_release=$2
archives=$3
. "$(dirname "${BASH_SOURCE[0]}")/native-sources.sh"
refuse() {
  echo "draft: $1" >&2
  exit 1
}

[ -n "$native_release" ] || refuse "no release is named for the native packages"
if [ "$native_release" = "$tag" ]; then
  rest=("$archives"/*)
else
  found=$(gh release view "$native_release" --json isDraft,url,assets \
    --jq '.isDraft, .url, .assets[].name') ||
    refuse "cannot read release $native_release, which should have the native packages"
  { read -r is_draft && read -r url; } <<<"$found"
  [ "$is_draft" = false ] || refuse "release $native_release is not published"
  for native in "${natives[@]}"; do
    grep -qxF "$native.zip" <<<"$found" || refuse "release $native_release has no $native.zip"
  done
  rest=(--notes "The native packages are those of release [$native_release]($url).")
fi
gh release create "$tag" --draft --verify-tag --title "$tag" "${rest[@]}"
