#!/usr/bin/env bash
# Builds the Tsunami iOS static library (libtsunami_ios_bridge.a) from Tsunami's
# patched Magnitude iOS Metal + Core ML ANE backend.
set -euo pipefail

IOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TSUNAMI_ROOT="$(cd "$IOS_DIR/.." && pwd)"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-18.0}"
export CARGO_PROFILE_RELEASE_DEBUG="${CARGO_PROFILE_RELEASE_DEBUG:-0}"
# Four compile jobs: on a 16 GB Mac, ten parallel rustc processes push it into swap.
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"

if [ ! -e "$TSUNAMI_ROOT/vendor/magnitude/inference/Cargo.toml" ]; then
  "$TSUNAMI_ROOT/patches/magnitude/apply.sh"
fi

# What plans are kept under: they are made again when the planning code changes, not with
# every install.
export TSUNAMI_PLANNER="$(cat "$TSUNAMI_ROOT"/patches/magnitude/000*.patch "$IOS_DIR"/bridge/src/plans.rs | shasum -a 256 | cut -c1-16)"
# TSUNAMI_DEV=1: rebuild only what changed. Slower code, minutes instead of half an hour.
[[ "${TSUNAMI_DEV:-}" == 1 ]] && export CARGO_INCREMENTAL=1

# TSUNAMI_STORE=1, for the App Store: without the local network, the debug routes and
# their launch variables.
features="--features debug-api"; [[ "${TSUNAMI_STORE:-}" == 1 ]] && features=""

echo "==> Building libtsunami_ios_bridge.a for aarch64-apple-ios (release) via Tsunami..."
cargo build \
  --manifest-path "$IOS_DIR/bridge/Cargo.toml" \
  --release \
  --target aarch64-apple-ios \
  $features

ls -lh "$IOS_DIR/bridge/target/aarch64-apple-ios/release/libtsunami_ios_bridge.a"
