#!/usr/bin/env bash
# The ten App Store pictures of appstore/README.md, in its order, named 01 to 10, each checked to be exactly
# 1320 x 2868. They come from ScreenshotTests (client/UITests), which share their helpers and labels with the clips.
#
#   dev/screenshots.sh [N...] [--sim | --phone] [--model VARIANT_ID]
#     --sim    (default) simulator + stand-in engine, for practising. Output: demo/practice/screenshots/practice-NN-*.png.
#              The replies and speeds in them are not real; never publish them.
#     --phone  USB-connected iPhone 16 Pro Max, real engine. Output: demo/screenshots/NN-*.png. UNTESTED on a phone.
#   --config NAME  the Xcode configuration for --phone (default Demo-AppStore: a Release build that keeps demo mode, which is the
#              App Store build's settings plus DemoMode). --sim always uses Debug.
#   --yes    skip the checklist --phone asks you to confirm.
#   Pictures for the store come only from --phone: every reply, speed and figure then comes from the phone. Take them only
#   after work/look, work/chat and work/artifacts are merged, and compare each with its design (printed at the end).
#   1 (tool ask card), 2 (marble game) and 10 (tools) need screens still being built: they skip until
#   DEMO_TOOLS=1 / DEMO_ARTIFACTS=1 is set. 5 (hardware profile running) needs the real engine to be caught mid-run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/demo/common.sh"

target=sim; numbers=(); phone_config=Demo-AppStore; yes=0
while [ $# -gt 0 ]; do
  case "$1" in
    --sim) target=sim ;;
    --phone) target=phone ;;
    --config) shift; phone_config="$1" ;;
    --yes) yes=1 ;;
    --model) shift; export DEMO_MODEL="$1" ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    [0-9]|[0-9][0-9]) numbers+=("$((10#$1))") ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

mkdir -p "$root/demo"
if [ "$target" = sim ]; then
  udid="$(sim_udid)"; [ -n "$udid" ] || { echo "no simulator named $sim_name" >&2; exit 1; }
  trap 'status_bar_off "$udid"; stop_stand_in_engine; release_sim_lock' EXIT
  take_sim_lock
  build_for_sim "$udid"
  prepare_sim_models "$udid"
  start_stand_in_engine
  status_bar_on "$udid"
  export DEMO_PRACTICE=1
  python3 -I "$root/dev/demo/shots.py" --target sim --udid "$udid" --root "$root" --dd "$work/dd" --out "$root/demo" ${numbers[@]+"${numbers[@]}"}
else
  unset DEMO_PORT
  cat <<'LIST'
Before the pictures, on the phone:
  - Focus off (no moon), no notifications, signal good, battery well charged and NOT charging (no green bolt:
    unplug it, or go over Wi-Fi), brightness up.
  - The models for picture 3 are downloaded: the original Qwen 4 35B A3B and LFM 3 1.7B (and Inkling 2 Mini if allowed).
  - A profile of the model has its GPU tuning done (picture 4 needs the check, not "Tune").
  - A model that thinks is chosen, so the Reasoning line of picture 9 exists.
LIST
  [ "$yes" = 1 ] || { read -r -p "All true? Press Enter to go on, Ctrl-C to stop. " _; }
  export DEMO_CONFIG="$phone_config"
  udid="${UDID:-$(phone_udid)}"; [ -n "$udid" ] || { echo "No available iPhone (plugged in + unlocked?)" >&2; exit 1; }
  python3 -I "$root/dev/demo/shots.py" --target phone --udid "$udid" --root "$root" --dd "$root/.build/phone-dd" --out "$root/demo" ${numbers[@]+"${numbers[@]}"}
fi

echo
echo "Compare each picture with its design in design/project before accepting it:"
echo "  01 ToolAsk  02 ArtCard  03 Picker  04 Profile  05 StartMid  06 SidebarHold  07 Main  08 Search  09 Attach  10 ToolLevels"
