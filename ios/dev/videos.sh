#!/usr/bin/env bash
# The six demo clips of appstore/README.md and SPEC.md ("Demo videos"), recorded on the iPhone, each as an MP4 (full size) and
# a GIF (600+ px wide, under 15 MB). The second script, after the pictures (dev/pictures.sh); the same rules, NOT RUN YET.
#
#   dev/videos.sh [clip...] [--check] [--model NAME] [--team ID] [--yes]
#     clips: chat tool artifact profiles add-model first-launch   (none: all six; artifact only if work/artifacts is merged)
# Output: demo/<clip>.mp4 and demo/<clip>.gif (demo/ is not in git). Working files: .build/work/.
#
# FIRST OF ALL, AND FOR AS LONG AS THE APP STORE BUILD IS ON THE PHONE: NOBODY OPENS TSUNAMI BY HAND. A normal start of
# that build moves the user's chats from the uncensored Qwen to the original, once. Only these scripts start it, in demo mode,
# which has chats and settings of its own. Put the personal build back afterwards.
#
# THE SAME RULES AS THE PICTURES. The App Store build in demo mode (Tsunami-AppStore scheme, Demo-AppStore configuration:
# optimized like the release), the demo's own chats, profiles and settings, real replies and speeds from the phone, no stand-in,
# nothing but Tsunami on screen. The five points by hand are those at the top of dev/pictures.sh. Each clip starts with the
# app open; every step is timed, waiting is sped up and labelled ("8x"), nothing is cut. A recording is deleted, and no file
# written, if a step is missing, the test fails, the clip is empty, or a banner or alert was on screen at a step.
#
# CLIPS 5 AND 6 DOWNLOAD LFM 3 (about 1 GiB). Clip 5 runs in the demo's own models folder: APFS clones of the phone's models
# without LFM 3 (TSUNAMI_DEMO=own), so it downloads it even if the phone has it for picture 3, and the clone and the download
# are deleted with the demo's folder. Clip 6 is a new install (TSUNAMI_DEMO=fresh): its own empty models folder and engine
# cache, so the hardware profile runs for real. The phone's own models and engine cache are never touched by either.
#
# THE BATTERY IN A RECORDING. The phone's status bar is recorded as it is, and over a cable it shows the charging battery (green
# bolt): that is how iOS draws it, so a clip taken over the cable would show it and no editing is allowed. So: Wi-Fi only,
# unplugged, 90 % or more, Low Power Mode off. The test refuses to start a step while the phone charges, is under 90 % or is in
# Low Power Mode, and the recording is then deleted. QuickTime's capture of the phone needs the cable and would always show the
# bolt: use devicectl over Wi-Fi, or an AirPlay mirror (DEMO_RECORD_CMD), instead. Not verified on a phone.
#
# HOW THE PHONE'S SCREEN IS RECORDED, AND THE RECORDING MARK. Default: `xcrun devicectl device capture screen-record` (written
# from --help; works over a cable or Wi-Fi-paired). That is Xcode's own device capture, which draws nothing into the video, and
# nothing on the phone's screen that I know of; but that is NOT VERIFIED. Control Center's screen recording is not used: it
# turns the clock red/blue. If the first clip's first frames show any mark (red or blue clock pill, a recording dot), discard
# every clip and use another source through DEMO_RECORD_CMD, a command with {out} for the file, that records the phone as
# displayed on this Mac: QuickTime Player "New Movie Recording" with the iPhone as the camera (needs the cable, so the battery
# shows the charging bolt: avoid for a tidy bar), or an AirPlay mirror of the phone to this Mac captured by
# `screencapture -v` (wireless). E.g. DEMO_RECORD_CMD='screencapture -v -x {out}' with the mirror window in front. The step
# timing lag (DEMO_LAG, seconds the video runs behind the step lines) is unmeasured; if clips look early or late, set it.
#
# TIME (an estimate): each clip is a real run: chat 5 to 8 min, tool 5, artifact 10 to 15, profiles 5, add-model 10 (download,
# a model load, a reply), first-launch 10 to 15 (hardware profile, download, optimize). About an hour in all.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/demo/common.sh"

check=0; yes=0; clips=(); model="Qwen 4 35B A3B"; team="${TEAM:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --check) check=1 ;;
    --yes) yes=1 ;;
    --model) shift; model="$1" ;;
    --team) shift; team="$1" ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    chat|tool|artifact|profiles|add-model|first-launch) clips+=("$1") ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
[ ${#clips[@]} -gt 0 ] || clips=(chat tool artifact profiles add-model first-launch)

unset DEMO_PRACTICE DEMO_PORT
work="$root/.build/work"; mkdir -p "$work"
udid="${UDID:-$(phone_udid)}"
[ -n "$udid" ] || { echo "No available iPhone: unlock it and connect it (cable, or paired over Wi-Fi)." >&2; exit 1; }
lib="$shared/magnitude-inference/target/aarch64-apple-ios/release"
[ -e "$lib/libtsunami_ios_bridge.a" ] || { echo "The real engine library is missing: $lib/libtsunami_ios_bridge.a. Build it first; this script never does." >&2; exit 1; }

cat <<LIST
NOBODY OPENS TSUNAMI BY HAND while the App Store build is on the phone (a normal start moves the real chats).
Clips ${clips[*]} on the phone $udid, App Store build, chat model "$model", recorded with ${DEMO_RECORD_CMD:-devicectl screen-record}.
Before: the five points at the top of dev/pictures.sh (unlocked, Focus off, charged and not charging, UI Automation on,
the original models and a tuned profile, the real engine library and signing).
LIST
[ "$yes" = 1 ] || read -r -p "All true? Enter to go on, Ctrl-C to stop. " _

export DEMO_SCHEME=Tsunami-AppStore DEMO_CONFIG=Demo-AppStore DEMO_MODEL="$model" DEMO_PREBUILT=1 DEMO_WORK="$work"
[ -z "${DEMO_ARTIFACTS:-}" ] && grep -q "ArtifactReply" "$root"/client/Tsunami/*.swift 2>/dev/null && export DEMO_ARTIFACTS=1
args="LIBRARY_SEARCH_PATHS=$lib -allowProvisioningUpdates"
[ -n "$team" ] && args="$args DEVELOPMENT_TEAM=$team"
export DEMO_XCODEBUILD_ARGS="$args"

echo "== building"
(cd "$root/client" && xcodegen generate >/dev/null &&
  xcodebuild build-for-testing -project Tsunami.xcodeproj -scheme "$DEMO_SCHEME" -configuration "$DEMO_CONFIG" -destination "id=$udid" \
    -derivedDataPath "$work/dd" $args -jobs 4 > "$work/build.log" 2>&1) \
  || { grep "error:" "$work/build.log" | sort -u | head; echo "build failed: $work/build.log" >&2; exit 1; }

echo "== preflight (saves nothing): demo store isolated, models there, a real reply from each"
python3 -I "$root/dev/demo/shots.py" --target phone --udid "$udid" --root "$root" --dd "$work/dd" --out "$root/demo" --config "$DEMO_CONFIG" --work "$work" --preflight
[ "$check" = 1 ] && { echo "Preflight passed."; exit 0; }

echo "== recording: ${clips[*]}"
python3 -I "$root/dev/demo/record.py" --target phone --udid "$udid" --root "$root" --dd "$work/dd" --out "$root/demo" "${clips[@]}"
echo "Look at the first frames of the first clip for any recording mark; if there is one, delete every clip, without describing them."
