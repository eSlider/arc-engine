#!/usr/bin/env bash
# changelog.sh — deterministic release notes from git commits.
#
# Same (from, to) range always produces the same bytes (LC_ALL=C, fixed format,
# no dates / authors / relative times). Merge commits are omitted.
#
# Usage:
#   scripts/changelog.sh                 # since latest v* tag .. HEAD
#   scripts/changelog.sh v0.2.0          # from tag .. HEAD
#   scripts/changelog.sh v0.1.0 v0.2.0   # between two refs
#   scripts/changelog.sh --version v0.3.0   # prepend a title line
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION=""
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --version) VERSION="${2:?}"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

FROM="${ARGS[0]:-}"
TO="${ARGS[1]:-HEAD}"

if [ -z "$FROM" ]; then
  FROM="$(git describe --tags --abbrev=0 --match 'v*' 2>/dev/null || true)"
  if [ -z "$FROM" ]; then
    FROM="$(git rev-list --max-parents=0 HEAD | LC_ALL=C sort | head -n1)"
  fi
fi

# Topological order, oldest first; subject + short hash only.
# LC_ALL=C keeps sort/collation stable across locales.
export LC_ALL=C
mapfile -t LINES < <(
  git log --no-merges --reverse --pretty=format:'%h%x09%s' "$FROM..$TO"
)

{
  if [ -n "$VERSION" ]; then
    printf '# %s\n\n' "$VERSION"
  fi
  printf 'Changes since `%s`:\n\n' "$FROM"
  if [ "${#LINES[@]}" -eq 0 ]; then
    printf -- '- (no non-merge commits)\n'
  else
    for line in "${LINES[@]}"; do
      hash="${line%%	*}"
      sub="${line#*	}"
      # Escape nothing exotic — subjects are plain text from our commits.
      printf -- '- %s (%s)\n' "$sub" "$hash"
    done
  fi
  printf '\n'
  printf 'Full range: `%s..%s`\n' "$FROM" "$(git rev-parse --short "$TO")"
} 
