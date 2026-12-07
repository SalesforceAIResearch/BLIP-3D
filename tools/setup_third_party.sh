#!/usr/bin/env bash
# Check out the pinned upstream TRELLIS.2 submodule and apply the BLIP-3D changes on top of it.
# Idempotent: re-running on an already patched checkout is a no-op.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH="${ROOT}/third_party/patches/trellis2-blip3d.patch"
cd "${ROOT}"
git submodule update --init --recursive third_party/TRELLIS.2
cd third_party/TRELLIS.2
if git apply --reverse --check "${PATCH}" 2>/dev/null; then
  echo "TRELLIS.2: BLIP-3D patch already applied"
else
  git apply "${PATCH}"
  echo "TRELLIS.2: applied $(grep -c '^diff --git' "${PATCH}")-file BLIP-3D patch"
fi
