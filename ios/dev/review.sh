#!/usr/bin/env bash
# The App Review recording (SPEC.md, "App Review recording"): a device XCUITest plays the typical flow on the USB-connected
# iPhone, in the recording app (online.lucasgelfond.ristretto.review, App Store configuration), while the Mac records the
# phone's screen. Nobody taps. The recording app is uninstalled and installed again right before, so it starts fresh;
# the person's own app and chats are never touched.
#
#   dev/review.sh build     build the app and the test runner (the engine library: ENGINE_LIB, a folder with libtsunami_ios_bridge.a)
#   dev/review.sh record    uninstall the recording app, run the test on the phone, record, trim to the launch
#
# Needs: Settings > Developer > Enable UI Automation on the phone, the phone unlocked and on the cable, ffmpeg.
# Output: .build/review-recording/review.mp4 (full size, portrait, no audio) and run.log.
set -euo pipefail
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dd="$root/.build/dd-review-test"; out="$root/.build/review-recording"
bundle=online.lucasgelfond.ristretto.review
team="${DEVELOPMENT_TEAM:-}"
lib="${ENGINE_LIB:-$root/.build/store-engine/aarch64-apple-ios/release}"
udid="${UDID:-$(xcrun devicectl list devices 2>/dev/null | awk '/physical/ && $0 !~ /unavailable/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) print $i}' | head -1)}"
mkdir -p "$out"

build() {
  (cd "$root/client" && xcodegen generate >/dev/null)
  (cd "$root/client" && xcodebuild -project Tsunami.xcodeproj -scheme Tsunami-Review -configuration Release-AppStore \
    -destination "generic/platform=iOS" -derivedDataPath "$dd" -allowProvisioningUpdates DEVELOPMENT_TEAM="$team" \
    APP_BUNDLE_ID="$bundle" DEBUG_INFORMATION_FORMAT=dwarf LIBRARY_SEARCH_PATHS="$lib" -jobs 4 build-for-testing) > "$out/build.log" 2>&1 \
    || { grep "error:" "$out/build.log" | sort -u | head; echo "build failed, see $out/build.log" >&2; exit 1; }
  echo "built: $dd"
}

record() {
  # devicectl's screen recording is not supported on iPhone, so the Mac records the iPhone as a
  # screen-capture device (as QuickTime does), with dev/review/rec.swift. The first time, iOS asks
  # whether the cable is headphones: answer "Other Device" once before recording.
  recbin="$out/rec"; [ -x "$recbin" ] || swiftc -O "$root/dev/review/rec.swift" -o "$recbin"
  rm -f "$out/raw.mov" "$out/review.mp4" "$out/run.log" "$out/rec.log"
  xcrun devicectl device uninstall app --device "$udid" "$bundle" >/dev/null 2>&1 || true   # only the recording app
  rec=""
  xcodebuild test-without-building -project "$root/client/Tsunami.xcodeproj" -scheme Tsunami-Review -configuration Release-AppStore \
    -destination "platform=iOS,id=$udid" -derivedDataPath "$dd" -allowProvisioningUpdates DEVELOPMENT_TEAM="$team" \
    APP_BUNDLE_ID="$bundle" -only-testing:TsunamiUITests/ReviewRecordingTests/testTheTypicalFlowFromTheFirstLaunch 2>&1 | while IFS= read -r line; do
      echo "$(date +%s.%N | cut -c1-14) $line" >> "$out/run.log"
      if [ -z "$rec" ] && [[ "$line" == *"Test Case"*"started"* ]]; then
        "$recbin" "$out/raw.mov" >> "$out/rec.log" 2>&1 &
        rec=$!; echo "$(date +%s.%N | cut -c1-14) RECORDER-START" >> "$out/run.log"
      fi
      [[ "$line" == *"TEST EXECUTE SUCCEEDED"* || "$line" == *"TEST EXECUTE FAILED"* || "$line" == *"TEST FAILED"* ]] && echo "$line"
      if [[ "$line" == *"Test Case"*"passed"* || "$line" == *"Test Case"*"failed"* ]]; then
        sleep 2; pkill -INT -f "$recbin" || true
      fi
    done || true
  pkill -INT -f "$recbin" 2>/dev/null || true
  sleep 5
  grep -E "Test Case .* (passed|failed)" "$out/run.log" | tail -1
  echo "raw recording: $out/raw.mov (trim to the launch by hand or: ffmpeg -ss N -i raw.mov -an -c:v libx264 -crf 14 review.mp4)"
}

case "${1:-}" in
  build) build ;;
  record) record ;;
  *) sed -n 2,13p "$0"; exit 2 ;;
esac
