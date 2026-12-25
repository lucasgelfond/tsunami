#!/usr/bin/env bash
# The ten App Store pictures, taken on the iPhone 16 Pro Max (1320 x 2868), in the order of appstore/README.md.
# ONE script for the phone. Nothing in it is practised or faked: no stand-in engine, no demo replies. The questions are
# scripted; every answer, speed, size and plan comes from the phone's own engine. NOT RUN YET on a phone.
#
#   dev/pictures.sh --check [--model NAME]    build, install and run the preflight only: saves no picture
#   dev/pictures.sh [N...] [--model NAME]     the pictures (default all ten; e.g. `dev/pictures.sh 3 4` for two)
#   --model NAME   the chat model, by everyday name (default "Qwen 4 35B A3B"); it should be one that thinks
#   --team ID      Xcode development team, if automatic signing needs it (env TEAM works too)
#   --yes          do not stop to ask whether the list below is done
# Pictures go to demo/screenshots/NN-*.png (demo/ is not in git). Working files: .build/work/ (build, logs, report).
#
# FIRST OF ALL, AND FOR AS LONG AS THE APP STORE BUILD IS ON THE PHONE: NOBODY OPENS TSUNAMI BY HAND. A normal start of
# that build moves the user's chats from the uncensored Qwen to the original, once. Only these scripts start it, in demo mode,
# which has chats and settings of its own. Put the personal build back afterwards.
#
# BY HAND, BEFORE (five points):
#   1. Unlocked, Auto-Lock on Never, Focus off (no moon), notifications cleared, Low Power Mode off.
#   2. Battery 90 % or more and NOT charging while the pictures are taken: no green bolt, Low Power Mode off. Pair the phone over
#      Wi-Fi once (Xcode > Window > Devices and Simulators > Connect via network), then unplug it. Strong Wi-Fi and signal. The
#      test itself refuses a picture while the phone charges, is under 90 % or is in Low Power Mode (nothing is edited).
#   3. Settings > Privacy & Security > Developer Mode on; Settings > Developer > Enable UI Automation on; this Mac trusted.
#   4. In the App Store build (its own bundle id: it sits beside the personal build, Tsunami Dev, and shares no data with it): the original
#      Qwen 4 35B A3B and LFM 3 1.7B downloaded (Inkling 2 Mini too, if its download is allowed), and a profile of the
#      chat model with GPU tuning done (Tune it once). The personal build's models have other file names and do not count.
#   5. The Tsunami-AppStore scheme builds here with the real engine: ../magnitude-inference/.../libtsunami_ios_bridge.a exists
#      (this script never builds it), and Xcode can sign for the phone.
#
# HOW THE PICTURES ARE TAKEN, WITHOUT A CABLE OR A TEST APP IN THEM. XCUITest (client/UITests/ScreenshotTests.swift) drives
# the App Store build in demo mode. Each picture is XCUIScreen's own screenshot, kept as a test attachment, so nothing is
# filmed, mirrored or cropped. The test runner is a second app on the phone but is never in front when a picture is taken;
# a picture is refused (nothing saved) if anything but Tsunami is on screen (banner, alert, another app) or a word like
# "uncensored" or "abliterated" is in view. Over Wi-Fi no cable is needed; a cable shows no mark in a picture.
# After the export the whole result bundle is deleted: only the ten pictures stay. Failure pictures are never saved.
# NOT KNOWN until a first run: whether iOS 26 shows an "automation running" mark in the status bar area. If the first picture
# shows any such mark, discard all of them.
#
# ISOLATION. Demo mode (TSUNAMI_DEMO=1, Tsunami/DemoMode.swift) uses its own folder for chats, profiles and settings; the
# phone's own chats, files and notifications are never read. The preflight below checks on the phone, before any picture,
# that the sidebar shows only the demo chats and that the models for picture 3 are present. Picture 5 (the hardware profile
# running) uses `fresh`: an empty engine cache and models folder of the demo's own, so the profile really runs; the real
# models are not touched. If a picture shows anything but Tsunami, delete it at once, without describing it.
#
# TIME (an estimate, not measured): preflight 3 min; 1 about 8 (two replies and the code); 2 about 2 (spare) or 10 to 15
# (artifact); 3 about 3 (a model load); 4 about 4; 5 about 3; 6, 7, 8 and 10 about 2 each; 9 about 10 (three replies).
# Replies run at 2 to 5 tok/s, so about 40 to 55 minutes in all, 25 if picture 2 is the spare. Each test starts the app anew.
#
# IF iOS ASKS FOR SOMETHING during a run, the test declines it (Don't Allow, Not Now, Cancel) and never accepts a
# permission; the picture is then taken only once the screen is Tsunami alone again, else the test fails. Nothing in the
# pictures needs camera, photos, notifications or location. A locked phone, a Developer Mode or trust prompt, or a pending
# passcode stops the run: unlock, fix, run again; finished pictures are kept, run only the missing numbers.
#
# THE APP STORE BUILD AGAINST THE PERSONAL BUILD (what would differ in a picture):
#   3 Select model: lists the models on the phone; the App Store build knows only the makers' originals (Qwen 4 35B A3B,
#     LFM 3 1.7B, Inkling 2 Mini); the personal build's finetunes are not listed.
#   4 Profile: header "<owner> · <quant>" shows the original repository owner and file's quant (e.g. unsloth), not the
#     personal build's "AtomicChat · AD-IQ2_XS".
#   7 Other models: search results are the same, but uncensored repositories may be among them; the test tries several
#     queries and takes the first with none of the banned words in view.
#   1, 2, 9: the model pill and speeds belong to the model used. 5, 6, 8, 10: no difference.
#   2: while work/artifacts is not merged (DEMO_ARTIFACTS is not 1) the spare of appstore/README.md, "Chat" (a new session),
#     is saved as 02-new-session-spare in its place.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/demo/common.sh"

check=0; yes=0; numbers=(); model="Qwen 4 35B A3B"; team="${TEAM:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --check) check=1 ;;
    --yes) yes=1 ;;
    --model) shift; model="$1" ;;
    --team) shift; team="$1" ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    [0-9]|[0-9][0-9]) numbers+=("$((10#$1))") ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

# Never the stand-in: no practice flag, no stand-in port.
unset DEMO_PRACTICE DEMO_PORT
work="$root/.build/work"; mkdir -p "$work"
udid="${UDID:-$(phone_udid)}"
[ -n "$udid" ] || { echo "No available iPhone: unlock it and connect it (cable, or paired over Wi-Fi)." >&2; exit 1; }
lib="$shared/magnitude-inference/target/aarch64-apple-ios/release"
[ -e "$lib/libtsunami_ios_bridge.a" ] || { echo "The real engine library is missing: $lib/libtsunami_ios_bridge.a. Build it first; this script never does." >&2; exit 1; }

cat <<LIST
NOBODY OPENS TSUNAMI BY HAND while the App Store build is on the phone (a normal start moves the real chats).
Pictures on the phone $udid, with the App Store build, chat model "$model".
Before: (1) unlocked, Auto-Lock never, Focus off, notifications cleared; (2) battery well charged and NOT charging
(paired over Wi-Fi, unplugged), strong signal; (3) Developer Mode and Enable UI Automation on; (4) the original models
downloaded and a tuned profile of the chat model; (5) the real engine library built and signing set up.
LIST
[ "$yes" = 1 ] || read -r -p "All five true? Enter to go on, Ctrl-C to stop. " _

export DEMO_SCHEME=Tsunami-AppStore DEMO_CONFIG=Demo-AppStore DEMO_MODEL="$model" DEMO_PREBUILT=1
[ -z "${DEMO_ARTIFACTS:-}" ] && grep -q "ArtifactReply" "$root"/client/Tsunami/*.swift 2>/dev/null && export DEMO_ARTIFACTS=1
echo "Artifacts: ${DEMO_ARTIFACTS:-not merged, so picture 2 becomes the spare (a new session)}"
args="LIBRARY_SEARCH_PATHS=$lib -allowProvisioningUpdates"
[ -n "$team" ] && args="$args DEVELOPMENT_TEAM=$team"
export DEMO_XCODEBUILD_ARGS="$args"

echo "== building (Tsunami-AppStore scheme, Demo-AppStore configuration: optimized like the release, with demo mode)"
(cd "$root/client" && xcodegen generate >/dev/null &&
  xcodebuild build-for-testing -project Tsunami.xcodeproj -scheme "$DEMO_SCHEME" -configuration "$DEMO_CONFIG" -destination "id=$udid" \
    -derivedDataPath "$work/dd" $args -jobs 4 > "$work/build.log" 2>&1) \
  || { grep "error:" "$work/build.log" | sort -u | head; echo "build failed: $work/build.log" >&2; exit 1; }

shots="python3 -I $root/dev/demo/shots.py --target phone --udid $udid --root $root --dd $work/dd --out $root/demo --config $DEMO_CONFIG --work $work"
echo "== preflight (saves nothing)"
$shots --preflight
[ "$check" = 1 ] && { echo "Preflight passed. Run again without --check for the pictures."; exit 0; }

echo "== the pictures"
status=0
$shots ${numbers[@]+"${numbers[@]}"} || status=$?
{
  echo "pictures $(date)"; ls -l "$root/demo/screenshots" 2>/dev/null
  echo "status $status"
} > "$work/report.txt"
echo
echo "Compare each picture with its design in design/project before accepting it:"
echo "  01 ToolAsk  02 ArtCard (or the spare, Chat)  03 Picker  04 Profile  05 StartMid  06 SidebarHold  07 Main  08 Search  09 Attach  10 ToolLevels"
echo "Anything that shows more than Tsunami: delete it at once, without describing it."
exit $status
