#!/usr/bin/env bash
# Proves, in the simulator, that demo mode leaves the owner's data alone, and that the proof itself can fail.
#   dev/demo/isolation-check.sh [--selftest]      (for the App Store code path: DEMO_SCHEME=Tsunami-AppStore DEMO_CONFIG=Demo-AppStore)
# Holds .build/sim.lock for the whole run (the simulator, its CPU and disk are shared).
#
# What it does: starts the app normally so it has settings, chats, a database and models of its own; seeds the state in which a
# normal start of the App Store build moves the chats from the uncensored Qwen to the original (the original whole, the uncensored
# files gone, a chat of the uncensored Qwen in the real chats file); snapshots; runs demo launches (TSUNAMI_DEMO=1 and fresh,
# each sending a message); snapshots again and compares; and ends with the counter-check: one NORMAL start, after which the chat
# must have moved and the move key must be in the app's own settings file. If it has not, the check could not notice anything,
# and the result is BROKEN.
# The app's settings are read from the app's own file, <container>/Library/Preferences/<bundle id>.plist (the app ended and
# given 3 s first), NOT through `simctl spawn defaults`, which reads and writes the device's file, which the app never sees.
# Everything is edited and read only while the simulator is SHUT DOWN (shutdown, edit or read, boot): the simulator has no killall,
# so its settings service cannot be restarted, and one that stays up keeps old values in memory and writes them back over an edit.
# No step the result depends on hides its errors.
# --selftest shows the check can fail: a normal start instead of the demo launches must make it report CHANGED, so BROKEN.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
selftest=0; [ "${1:-}" = "--selftest" ] && selftest=1
udid="$(sim_udid)"; [ -n "$udid" ] || { echo "no simulator named $sim_name" >&2; exit 1; }
trap 'stop_stand_in_engine; release_sim_lock' EXIT
take_sim_lock
build_for_sim "$udid"
prepare_sim_models "$udid"
start_stand_in_engine

sim_down() { xcrun simctl shutdown "$udid" || true; xcrun simctl list devices | grep -F "$udid" | grep -q "Shutdown" || { echo "BROKEN: the simulator did not shut down"; exit 1; }; }
sim_up() {
  xcrun simctl boot "$udid" 2>/dev/null || true       # already booted is fine
  xcrun simctl bootstatus "$udid" -b >/dev/null
  sleep 8                                              # right after a boot, a terminate may find nothing
}
launch() {   # launch <environment...>: boots if needed, starts the app, lets it work, ends it, shuts the simulator down
  sim_up
  xcrun simctl terminate "$udid" $app 2>/dev/null || true   # nothing running is fine
  local pairs=(); for kv in "$@"; do pairs+=("SIMCTL_CHILD_$kv"); done
  env ${pairs[@]+"${pairs[@]}"} SIMCTL_CHILD_TSUNAMI_PORT="$DEMO_PORT" xcrun simctl launch "$udid" $app >/dev/null
  sleep 25
  xcrun simctl terminate "$udid" $app
  sleep 3
  sim_down
}

# 1. the owner's side: a normal launch (no TSUNAMI_DEMO), so the app writes settings, the database and chats of its own.
container="$(xcrun simctl get_app_container "$udid" $app data)"   # while the simulator is up, from the install in prepare_sim_models
plist="$container/Library/Preferences/$app.plist"
launch
[ -s "$plist" ] || { echo "BROKEN: the app's own settings file is missing or empty after a normal start: $plist"; exit 1; }
# A marker in that file, put there while the app is not running (the app reads it at its next launch).
plutil -replace tsunami_owner_marker -string "do-not-touch" "$plist"
# The chat move happens once, and the first normal start above may already have marked it done: arm it again, so that the
# counter-check at the end can see a normal start move the chat and write the key.
plutil -remove tsunami_chats_moved_to_original_qwen "$plist" 2>/dev/null || true
echo '[{"id":"owner-chat","title":"Owner chat","updatedAt":1,"modelId":"qwen4-35b-a3b-uncensored-iq2_xs","messages":[]}]' > "$container/Documents/tsunami_chats.json"
# The state in which a normal start moves the chats (ModelCatalog.qwenToMoveTo): the original whole (sparse files of the exact
# sizes: no disk space) and no uncensored file.
models="$container/Documents/Models"
rm -f "$models"/Qwen4-35B-A3B-Uncensored-AD-*.gguf
mkfile -n 12954108000 "$models/unsloth--Qwen4-35B-A3B-GGUF--UD-IQ2_XS--Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
mkfile -n 11520258240 "$models/unsloth--Qwen4-35B-A3B-GGUF--UD-IQ2_XS--Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"

snapshot() {
  # The database first: reading it checkpoints its WAL, which rewrites the file bytes, so hash it afterwards.
  [ -e "$container/Documents/tsunami.sqlite" ] && sqlite3 "$container/Documents/tsunami.sqlite" .dump > "$1.sqldump" || : > "$1.sqldump"
  [ -s "$plist" ] || { echo "BROKEN: the app's settings file is missing or empty: $plist"; exit 1; }
  plutil -convert xml1 -o - "$plist" > "$1.defaults"
  (cd "$container/Documents" && find . -type f ! -path './Models/*' ! -name tsunami-stderr.log ! -name '*.sqlite-wal' ! -name '*.sqlite-shm' -exec shasum {} + | sort -k2) > "$1.documents"
  # The models folder by name and size (sparse files here; hashing them would read gigabytes of zeros).
  (cd "$container/Documents/Models" 2>/dev/null && find . -type f -exec stat -f "%N %z" {} + | sort) >> "$1.documents" || :
  (cd "$container/Library/Application Support" 2>/dev/null && find . -type f ! -path './TsunamiDemo/*' -exec shasum {} + | sort -k2) > "$1.support" || : > "$1.support"
}
snapshot "$work/iso-before"
# A stale state must never look like a result: the one-time move key must be absent before the launches.
grep -q "moved_to_original_qwen" "$work/iso-before.defaults" && { echo "BROKEN: the chat-move key was already in the settings file before the launches (stale state)"; exit 1; }
grep -q "tsunami_selected_model\|tsunami_" "$work/iso-before.defaults" || { echo "BROKEN: no settings of the app in its own file"; exit 1; }
grep -q "do-not-touch" "$work/iso-before.defaults" || { echo "BROKEN: the marker is not in the settings file"; exit 1; }
echo "== before: $(wc -l < "$work/iso-before.documents") lines of files, $(grep -c . "$work/iso-before.defaults") lines of settings"

# 2. the launches that must change nothing (demo), or, for --selftest, one that must (a normal start).
if [ "$selftest" = 1 ]; then
  launch
else
  for flavor in 1 fresh; do
    launch TSUNAMI_DEMO="$flavor" TSUNAMI_SEND="Hello from the demo" TSUNAMI_DEMO_MODEL="inkling-2-mini-iq2_s"
    echo "demo launch ($flavor) done"
  done
  ls "$container/Library/Preferences" "$container/Library/Application Support/TsunamiDemo" 2>&1 | head -20
fi

# 3. compare
snapshot "$work/iso-after"
fail=0
for part in defaults documents support sqldump; do
  if diff "$work/iso-before.$part" "$work/iso-after.$part" > "$work/iso-$part.diff"; then echo "unchanged: $part"; else echo "CHANGED: $part"; cat "$work/iso-$part.diff"; fail=1; fi
done
if [ "$selftest" = 1 ]; then
  [ "$fail" = 1 ] && { echo "SELFTEST OK: the check noticed a normal start (so it can fail)"; exit 0; } || { echo "SELFTEST BROKEN: a normal start changed nothing the check looks at"; exit 1; }
fi
grep -q "qwen4-35b-a3b-uncensored-iq2_xs" "$container/Documents/tsunami_chats.json" || { echo "the owner's chat was moved to another model"; fail=1; }
grep -q "moved_to_original_qwen" "$work/iso-after.defaults" && { echo "the owner's settings got the chat-move key"; fail=1; }
grep -q "do-not-touch" "$work/iso-after.defaults" || { echo "the owner's marker is gone"; fail=1; }
[ -s "$container/Library/Preferences/$app.demo.plist" ] && echo "the demo's own settings file exists (expected): $app.demo.plist"
[ "$fail" = 0 ] || { echo "ISOLATION BROKEN"; exit 1; }

# 4. the counter-check: a normal start now must move the chat and write the key into the app's own settings file.
launch
plutil -convert xml1 -o - "$plist" > "$work/iso-normal.defaults"
if grep -q "qwen4-35b-a3b-uncensored-iq2_xs" "$container/Documents/tsunami_chats.json"; then echo "BROKEN: a normal start did not move the chat, so this state proves nothing"; exit 1; fi
grep -q "moved_to_original_qwen" "$work/iso-normal.defaults" || { echo "BROKEN: a normal start did not write the move key into the settings file, so the settings comparison proves nothing"; exit 1; }
echo "counter-check: a normal start moved the chat and wrote the key into the app's own settings file"
echo "ISOLATION OK"
