#!/usr/bin/env bash
# Check out llama.cpp and apply the SealKV patch.
#
# usage: scripts/prepare.sh [REF] [DEST]
#
#   REF   latest  newest upstream build tag (bNNNNN), the default
#         master  tip of the upstream master branch
#         other   any upstream tag, branch or commit SHA
#   DEST  checkout directory, default ./llama.cpp
#
# env:
#   LLAMA_CPP_REPO  upstream URL, default https://github.com/ggml-org/llama.cpp
#   SEALKV_PATCH    patch file, default patches/sealkv.patch
#
# The patch is applied to the index and work tree, not committed, so the
# llama.cpp build number and commit stay the upstream values.
# If a strict apply fails, a 3-way merge is tried. When it succeeds, the
# rebased patch is written to $DEST/sealkv-refreshed.patch.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REF="${1:-latest}"
DEST="${2:-$ROOT/llama.cpp}"
REPO="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp}"
PATCH="$(realpath "${SEALKV_PATCH:-$ROOT/patches/sealkv.patch}")"

log() { echo "prepare: $*" >&2; }

out() {
    echo "$1=$2"
    if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
        echo "$1=$2" >> "$GITHUB_OUTPUT"
    fi
}

if [[ "$REF" == "latest" ]]; then
    REF="$(git ls-remote --tags --refs "$REPO" 'b*' | sed 's#.*refs/tags/##' | grep -E '^b[0-9]+$' | sort -V | tail -n 1)"
    [[ -n "$REF" ]] || { log "no bNNNN tag found in $REPO"; exit 1; }
    log "latest upstream build tag is $REF"
fi

# keep LF line endings on Windows, the patch has LF
if [[ ! -d "$DEST/.git" ]]; then
    log "cloning $REPO into $DEST"
    # tree:0 fetches commits only: rev-list --count (the build number) works, files come on checkout
    git -c core.autocrlf=false clone --quiet --filter=tree:0 --no-checkout "$REPO" "$DEST"
fi

cd "$DEST"
git config core.autocrlf false
git config advice.detachedHead false

if ! git rev-parse --verify --quiet "$REF^{commit}" >/dev/null || [[ "$REF" == "master" ]]; then
    git fetch --quiet --tags origin "$REF" 2>/dev/null || git fetch --quiet --tags origin
fi
if git rev-parse --verify --quiet "origin/$REF^{commit}" >/dev/null; then
    REF="origin/$REF"
fi
SHA="$(git rev-parse --verify "$REF^{commit}")"

log "checking out $SHA"
git checkout --quiet --force --detach "$SHA"
git reset --quiet --hard
git clean --quiet -fd

BUILD_NUMBER="$(git rev-list --count HEAD)"
TAG="$(git tag --points-at HEAD | grep -m 1 -E '^b[0-9]+$' || true)"
[[ -n "$TAG" ]] || TAG="b${BUILD_NUMBER}-$(git rev-parse --short=7 HEAD)"

REFRESHED=false
rm -f sealkv-refreshed.patch
if git apply --index --whitespace=nowarn "$PATCH" 2>/dev/null; then
    log "patch applied cleanly"
else
    log "patch does not apply cleanly, trying a 3-way merge"
    if ! git apply --index --3way --whitespace=nowarn "$PATCH"; then
        log "3-way merge failed, conflicts:"
        git diff --name-only --diff-filter=U >&2 || true
        log "rebase the patch on $SHA by hand, see README.md"
        exit 1
    fi
    git diff --cached --full-index --binary > sealkv-refreshed.patch
    REFRESHED=true
    log "3-way merge succeeded, rebased patch: $DEST/sealkv-refreshed.patch"
fi

# identifies the applied change, stays the same when only the patch context was rebased
PATCH_ID="$(git diff --cached | git hash-object --stdin | cut -c1-8)"

out sha "$SHA"
out tag "$TAG"
out build_number "$BUILD_NUMBER"
out refreshed "$REFRESHED"
out patch_id "$PATCH_ID"
