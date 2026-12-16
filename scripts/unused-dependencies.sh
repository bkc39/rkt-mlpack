#!/usr/bin/env bash
# Print the unused dependencies that the log of `raco setup --unused-pkg-deps`
# reports, and fail if there are any. The other arguments name packages that are
# used only at run time, which the report cannot see.
set -euo pipefail

log=$1
shift
unused=$(awk '/unused dependenc/ { on = 1; next }
  on && /^  (for package|on package)/ { next }
  on && /^ +"/ { gsub(/[ "]/, ""); print; next }
  { on = 0 }' "$log" | sort -u)
for package in "$@"; do
  unused=$(grep -vxF "$package" <<<"$unused" || true)
done
[ -z "$unused" ] || {
  echo "unused dependencies: ${unused//$'\n'/ }" >&2
  exit 1
}
