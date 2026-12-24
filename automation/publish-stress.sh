#!/usr/bin/env bash
# Publish a single aggregate result on an isolated, fast-forward-only branch.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
branch=refs/heads/automation/robustness
file=artifacts/stress.json
test -s "$file" && test ! -L "$file" || exit 1
blob=$(git hash-object -w -- "$file")
tree=$(printf '100644 blob %s\tstress.json\n' "$blob" | git mktree)
remote=$(git ls-remote --refs origin "$branch")
parent=()
if [[ -n "$remote" ]]; then
  git fetch --no-tags origin "$branch"
  previous=$(git rev-parse FETCH_HEAD)
  if [[ "$(git rev-parse "$previous^{tree}")" = "$tree" ]]; then
    echo "No changed metrics. Skipping publication."
    exit 0
  fi
  if [[ "$(git ls-tree --name-only "$previous")" != "stress.json" ]]; then
    echo "Unexpected files on the destination branch. Aborting." >&2
    exit 1
  fi
  parent=(-p "$previous")
fi
commit=$(git commit-tree "$tree" "${parent[@]}" -m "Check sensitivity to shuffled activity flags at $(git rev-parse --short HEAD)")
git push origin "$commit:$branch"
