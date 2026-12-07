#!/usr/bin/env bash
# next-version.sh — compute the next semver tag from conventional commits.
#
# Bump rules (highest wins) over commits since the latest v* tag:
#   BREAKING CHANGE / feat!: / fix!: / …!  → major
#   feat:                                  → minor
#   fix:|perf:|refactor:|revert:           → patch
#   only docs|chore|ci|test|style          → skip (exit 2, prints "skip")
#
# Usage:
#   scripts/next-version.sh           # prints vX.Y.Z or "skip"
#   scripts/next-version.sh --force-patch
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export LC_ALL=C

FORCE_PATCH=0
[ "${1:-}" = "--force-patch" ] && FORCE_PATCH=1

LAST="$(git describe --tags --abbrev=0 --match 'v*' 2>/dev/null || echo 'v0.0.0')"
RAW="${LAST#v}"
IFS=. read -r MAJOR MINOR PATCH <<<"$RAW"
MAJOR="${MAJOR:-0}"
MINOR="${MINOR:-0}"
PATCH="${PATCH:-0}"

mapfile -t SUBJECTS < <(git log --no-merges --pretty=format:'%s' "$LAST..HEAD")
mapfile -t BODIES < <(git log --no-merges --pretty=format:'%b' "$LAST..HEAD")

if [ "${#SUBJECTS[@]}" -eq 0 ] && [ "$FORCE_PATCH" -eq 0 ]; then
  echo "skip"
  exit 2
fi

bump=none
for s in "${SUBJECTS[@]}"; do
  case "$s" in
    *!:* | *"!"*)
      # conventional commit breaking marker on type
      if [[ "$s" =~ ^(feat|fix|perf|refactor|chore|docs|ci|test|style|build|revert)!: ]]; then
        bump=major
        break
      fi
      ;;
  esac
done

if [ "$bump" = "none" ]; then
  for b in "${BODIES[@]}"; do
    if printf '%s\n' "$b" | grep -q '^BREAKING CHANGE:'; then
      bump=major
      break
    fi
  done
fi

if [ "$bump" = "none" ]; then
  for s in "${SUBJECTS[@]}"; do
    case "$s" in
      feat:*|feat\(*\):*) bump=minor; break ;;
    esac
  done
fi

if [ "$bump" = "none" ]; then
  for s in "${SUBJECTS[@]}"; do
    case "$s" in
      fix:*|fix\(*\):*|perf:*|perf\(*\):*|refactor:*|refactor\(*\):*|revert:*|revert\(*\):*)
        bump=patch; break ;;
    esac
  done
fi

if [ "$bump" = "none" ]; then
  if [ "$FORCE_PATCH" -eq 1 ]; then
    bump=patch
  else
    # docs/chore/ci/test only — no release
    echo "skip"
    exit 2
  fi
fi

case "$bump" in
  major) MAJOR=$((MAJOR + 1)); MINOR=0; PATCH=0 ;;
  minor) MINOR=$((MINOR + 1)); PATCH=0 ;;
  patch) PATCH=$((PATCH + 1)) ;;
esac

printf 'v%d.%d.%d\n' "$MAJOR" "$MINOR" "$PATCH"
