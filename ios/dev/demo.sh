#!/usr/bin/env bash
# The demo clips of SPEC.md ("Demo videos"): runs one UI test per clip while recording the screen, speeds up the
# waiting, and exports an MP4 (full size) and a GIF (600+ px wide, under 15 MB) per clip.
#
#   dev/demo.sh [clip...] [--sim | --phone] [--model VARIANT_ID] [--keep-raw]
#     clips: chat tool artifact profiles add-model first-launch   (none: all six)
#     --sim    (default) the simulator against the stand-in engine, for practising the script. Output goes to
#              demo/practice/practice-<clip>.*; the replies and speeds in it are NOT real and must never be published.
#     --phone  the USB-connected iPhone with the real engine; output goes to demo/<clip>.*. UNTESTED: written
#              from `devicectl ... --help`, never run on a phone. See the notes in dev/demo/record.py.
#     --model  the model the chat starts with (TSUNAMI_DEMO_MODEL), e.g. an original, not an abliterated one.
#
# `tool` and `artifact` need screens that are still being built: they skip with a message until DEMO_TOOLS=1 /
# DEMO_ARTIFACTS=1 is set in the environment.
# --sim has its own lane: the "iPhone 18 Pro Max" simulator (DEMO_SIM) and a stand-in engine on port 18431 (DEMO_PORT); the shared .build/sim.lock is held for the whole run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/demo/common.sh"

target=sim; clips=(); extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sim) target=sim ;;
    --phone) target=phone ;;
    --keep-raw) extra+=(--keep-raw) ;;
    --model) shift; export DEMO_MODEL="$1" ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    chat|tool|artifact|profiles|add-model|first-launch) clips+=("$1") ;;
    all) ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
[ ${#clips[@]} -gt 0 ] || clips=(chat tool artifact profiles add-model first-launch)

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
  python3 -I "$root/dev/demo/record.py" --target sim --udid "$udid" --root "$root" --dd "$work/dd" \
    --out "$root/demo" ${extra[@]+"${extra[@]}"} "${clips[@]}"
else
  unset DEMO_PORT
  udid="${UDID:-$(phone_udid)}"; [ -n "$udid" ] || { echo "No available iPhone (plugged in + unlocked?)" >&2; exit 1; }
  python3 -I "$root/dev/demo/record.py" --target phone --udid "$udid" --root "$root" --dd "$root/.build/phone-dd" \
    --out "$root/demo" ${extra[@]+"${extra[@]}"} "${clips[@]}"
fi
