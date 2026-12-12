#!/usr/bin/env bash
# Write patches/sealkv.patch from a patched llama.cpp checkout and record its base commit.
#
# usage: scripts/refresh-patch.sh [DEST]
#
#   DEST  llama.cpp checkout made by scripts/prepare.sh, default ./llama.cpp
#
# All changes in DEST (staged, unstaged and new files) become the new patch.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/llama.cpp}"

cd "$DEST"
git add -A -- . ':!sealkv-refreshed.patch'

# no grep -q: an early exit breaks the pipe and pipefail hides the match
if git diff --cached HEAD | grep -E '^\+(<<<<<<<|>>>>>>>)( |$)' >&2; then
    echo "refresh-patch: conflict markers found, resolve them first" >&2
    exit 1
fi

git diff --cached --full-index --binary HEAD > "$ROOT/patches/sealkv.patch"
git rev-parse HEAD > "$ROOT/patches/BASE"

echo "refresh-patch: wrote patches/sealkv.patch against $(git rev-parse --short HEAD)"
git diff --cached --stat HEAD | tail -n 1
