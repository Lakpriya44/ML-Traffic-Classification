#!/usr/bin/env bash
# Fails if commits in a range, or tracked files, mention the blocked AI keywords.
# Usage: scripts/check_no_ai_mentions.sh <base-sha> <head-sha>
# The pattern is split so this file does not match itself.
set -euo pipefail

PATTERN='cl''aude|anthro''pic'
BASE="${1:-}"
HEAD="${2:-HEAD}"
ZERO=0000000000000000000000000000000000000000
fail=0

if [ -z "$BASE" ] || [ "$BASE" = "$ZERO" ] || ! git cat-file -e "$BASE^{commit}" 2>/dev/null; then
  BASE="$(git merge-base origin/main "$HEAD" 2>/dev/null || true)"
fi
RANGE="$HEAD"
[ -n "$BASE" ] && RANGE="$BASE..$HEAD"

echo "Checking commits in $RANGE"
for sha in $(git rev-list "$RANGE"); do
  # GitHub's automatic "Merge pull request #N from owner/branch" line only
  # names a branch, so it is skipped.
  info="$(git show -s --format='%an <%ae>%n%cn <%ce>%n%B' "$sha" \
    | grep -Ev '^Merge pull request #[0-9]+ from [^ ]+$' || true)"
  if echo "$info" | grep -Eiq "$PATTERN"; then
    echo "::error::Commit $sha mentions a blocked keyword:"
    echo "$info" | grep -Ein "$PATTERN" | sed 's/^/    /'
    fail=1
  fi
done

echo "Checking file names and contents at $HEAD"
names="$(git ls-tree -r --name-only "$HEAD" | grep -Ei "$PATTERN" || true)"
if [ -n "$names" ]; then
  echo "::error::File names mention a blocked keyword:"
  echo "$names" | sed 's/^/    /'
  fail=1
fi
hits="$(git grep -IEin "$PATTERN" "$HEAD" -- . || true)"
if [ -n "$hits" ]; then
  echo "::error::File contents mention a blocked keyword:"
  echo "$hits" | sed 's/^/    /'
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "Remove the keyword (including Co-Authored-By trailers) and rewrite the commits before pushing."
  exit 1
fi
echo "No blocked keywords found."
