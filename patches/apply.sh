#!/usr/bin/env bash
set -euo pipefail

# Applies Tsunami's vendored upstream-pending Magnitude PR patches onto a local
# Magnitude checkout at vendor/magnitude (or a custom directory passed as $1).
#
# Vendored PRs (all open/planned upstream on magnitudedev/magnitude — would love to upstream!):
#   0001 — PR #646: SentencePiece BPE tokenizer for Nanbeige
#   0002 — PR #647: Nanbeige looped-Llama architecture family recognition
#   0003 — PR #814: ExternalDrafter seam for out-of-executor ANE / Core ML drafters
#   0004 — wasm32 fallback stubs in seismic-io for family registry + dflash contracts
#   0005 — wasm32 feature gate + fancy-regex in magnitude-chat for ByteBpeTokenizer
#   0006 — iOS (aarch64-apple-ios) Metal target, os_proc_available_memory() jetsam budget,
#          CUDA/Vulkan strip, QoS, timeline/GPU telemetry, and iOS background cut_off/continuation
#   0007 — Parametric affine KV cache codecs (K8/K4/K2 x V8/V4/V2) in Metal attention kernels
#   0008 — Cross-layer MoE expert SSD prefetch foresight (Prefetch::foresee)
#   0009 — Measurement keys that stay the same across iOS reboots
#   0010 — plan_banked on measurements already read, for planning many quants in a row
#   0011 — a separate-draft load can draft with an installed ExternalDrafter (Core ML on the Neural Engine)
#   0012 — every token an ExternalDrafter proposes is verified: its drafting time is not free (belongs in PR #814)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="${1:-$ROOT_DIR/vendor/magnitude}"
UPSTREAM_REPO="${MAGNITUDE_REPO:-https://github.com/magnitudedev/magnitude.git}"
BASE_REV="${MAGNITUDE_BASE_REV:-3ba3f7b}"

if [ ! -d "$TARGET_DIR/.git" ]; then
  echo "Cloning magnitudedev/magnitude ($BASE_REV) into $TARGET_DIR..."
  mkdir -p "$(dirname "$TARGET_DIR")"
  if [ -e "$ROOT_DIR/../magnitude-external-drafter/.git" ]; then
    git clone --no-hardlinks "$ROOT_DIR/../magnitude-external-drafter" "$TARGET_DIR"
    git -C "$TARGET_DIR" checkout "$BASE_REV"
  else
    git clone --depth 1 "$UPSTREAM_REPO" "$TARGET_DIR"
  fi
fi

git -C "$TARGET_DIR" checkout --force "$BASE_REV" 2>/dev/null || true
git -C "$TARGET_DIR" reset --hard HEAD
git -C "$TARGET_DIR" clean -fd -- .changeset inference/engine/generation/src/external.rs 2>/dev/null || true

for patch in "$SCRIPT_DIR"/00*.patch; do
  name="$(basename "$patch")"
  echo "Applying $name..."
  if git -C "$TARGET_DIR" apply --check "$patch" 2>/dev/null; then
    git -C "$TARGET_DIR" apply "$patch"
  elif git -C "$TARGET_DIR" apply --3way --check "$patch" 2>/dev/null; then
    git -C "$TARGET_DIR" apply --3way "$patch"
  else
    echo "ERROR: patch $name failed to apply cleanly against $(git -C "$TARGET_DIR" rev-parse --short HEAD)" >&2
    exit 1
  fi
done

echo "Done! Vendored Magnitude with Nanbeige + ExternalDrafter patches is ready at: $TARGET_DIR"
