#!/usr/bin/env bash
# Drive a Tsunami load + timed generation on a USB-connected iPhone, without touching the UI.
#
#   dev/device-test.sh [method] [model-file]
#     method:     mtp (default) | auto | plain | dflash2
#     model-file: GGUF name in the app's Documents/Models (default Qwen4 IQ2_XS)
#   env: CONTEXT (tokens, default 32768), KV (dense|affine-k8v4|rotated-k4v4),
#        WEIGHT_CAP (bytes of weights to hold: fewer expert slots), OUT (log folder),
#        TUNE=true (tune missing kernels during the load), REPEAT (timed generations, default 1),
#        TIMELINE_OUT (save /api/debug/timeline here; launch with TSUNAMI_TIMELINE=1),
#        LAUNCH_ENV (JSON env for the app, e.g. '{"TSUNAMI_FORESEE":"0"}')
#
# Needs: Xcode (devicectl), libimobiledevice (iproxy), an unlocked phone with Tsunami installed.
set -euo pipefail

METHOD="${1:-mtp}"
MODEL_FILE="${2:-Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf}"
DRAFT_FILE="${DRAFT_FILE:-Qwen4-35B-A3B-DFlash2-BF16.gguf}"
BUNDLE="online.lucasgelfond.tsunami.dev"
PORT=18421
# PHONE_HOST=<ip>: reach the app over Wi-Fi (launches it with TSUNAMI_LAN=1) instead of a USB forward.
HOST="${PHONE_HOST:-127.0.0.1}"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
OUT="${OUT:-$(mktemp -d -t tsunami-device-test)}"; mkdir -p "$OUT"

udid="${UDID:-$(xcrun devicectl list devices 2>/dev/null | awk '/physical/ && $0 !~ /unavailable/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) print $i}' | head -1)}"
[[ -n "$udid" ]] || { echo "No available iPhone (plugged in + unlocked?)" >&2; exit 1; }
echo "==> device $udid · method=$METHOD · model=$MODEL_FILE · logs in $OUT"

pull() { # pull <container path> <dest>
  xcrun devicectl device copy from --device "$udid" --domain-type appDataContainer \
    --domain-identifier "$BUNDLE" --source "$1" --destination "$2" >/dev/null 2>&1 || true
}

echo "==> launching app"
if [[ -n "${PHONE_HOST:-}" ]]; then
  LAUNCH_ENV="$(python3 -c 'import json,sys; e=json.loads(sys.argv[1] or "{}"); e["TSUNAMI_LAN"]="1"; print(json.dumps(e))' "${LAUNCH_ENV:-}")"
fi
xcrun devicectl device process launch --terminate-existing --device "$udid" ${LAUNCH_ENV:+--environment-variables "$LAUNCH_ENV"} "$BUNDLE" >/dev/null

pkill -f "iproxy -u $udid $PORT:$PORT" 2>/dev/null || true
# Over USB when the phone is on the cable, else over the network (Wi-Fi pairing).
IPROXY=""
if [[ -z "${PHONE_HOST:-}" ]]; then
  net=""; idevice_id -l 2>/dev/null | grep -qi "$udid" || net="-n"
  iproxy $net -u "$udid" "$PORT:$PORT" >"$OUT/iproxy.log" 2>&1 &
  IPROXY=$!
fi
trap '[[ -n "$IPROXY" ]] && kill $IPROXY 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do curl -sf -m 2 "http://$HOST:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf -m 2 "http://$HOST:$PORT/health" >/dev/null || { echo "Engine never answered (app in foreground?)" >&2; exit 1; }

# The data container path is printed by the app at launch (stderr is redirected to Documents).
pull Documents/tsunami-stderr.log "$OUT/stderr.log"
container="$(grep -o 'cache=/var/mobile/Containers/Data/Application/[^/]*' "$OUT/stderr.log" | tail -1 | cut -d= -f2)"
[[ -n "$container" ]] || { echo "Could not find app container path in stderr log" >&2; exit 1; }
models="$container/Documents/Models"

body=$(printf '{"model_id":"device-test","model_path":"%s/%s","method":"%s","context_tokens":%s,"kv_codec":"%s","lookahead":true,"tune_kernels":%s%s%s}' \
  "$models" "$MODEL_FILE" "$METHOD" "${CONTEXT:-32768}" "${KV:-affine-k8v4}" "${TUNE:-false}" \
  "$([[ -n "${WEIGHT_CAP:-}" ]] && printf ',"weight_cap_bytes":%s' "$WEIGHT_CAP")" \
  "$([[ "$METHOD" == mtp || "$METHOD" == plain ]] || printf ',"draft_path":"%s/%s"' "$models" "$DRAFT_FILE")")
echo "==> load: $(curl -s -m 10 -X POST -H 'Content-Type: application/json' -d "$body" "http://$HOST:$PORT/api/model/load")"

start=$(date +%s); last=""
while :; do
  st="$(curl -s -m 3 "http://$HOST:$PORT/api/model/status" || true)"
  if [[ -z "$st" ]]; then
    echo "!! engine stopped answering after $(( $(date +%s) - start ))s — app likely killed"
    xcrun devicectl device info files --device "$udid" --domain-type systemCrashLogs 2>/dev/null \
      | grep -E 'Tsunami|Jetsam' | tail -5
    pull Documents/tsunami-stderr.log "$OUT/stderr.log"; tail -20 "$OUT/stderr.log"; exit 2
  fi
  line="$(python3 -c 'import json,sys; s=json.loads(sys.argv[1]); print(s["state"], "|", s.get("stage"), "|", s.get("progress"), "| drafting=", s.get("drafting"), "| avail=%.2fGB" % ((s.get("available_memory_bytes") or 0)/2**30), "|", s.get("error") or "")' "$st")"
  [[ "$line" != "$last" ]] && echo "   $(( $(date +%s) - start ))s  $line" && last="$line"
  case "$line" in ready*) break;; error*) exit 3;; esac
  sleep 2
done

echo "==> timed generation (256 tokens, thinking off) × ${REPEAT:-1}"
python3 - "$PORT" "${REPEAT:-1}" "$HOST" <<'PY'
import json, statistics, sys, time, urllib.request
port, repeat, host = sys.argv[1], int(sys.argv[2]), sys.argv[3]
body = json.dumps({"model": "device-test", "stream": True, "max_tokens": 256, "enable_thinking": False,
                   "stream_options": {"include_usage": True},
                   "messages": [{"role": "user", "content": "Write a Metal compute kernel that adds two float arrays, with a short explanation."}]}).encode()
def once():
    req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            for ch in json.loads(line[6:]).get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    first = first or time.time(); n += 1
    t1 = time.time()
    return first - t0, n / max(t1 - first, 1e-6), n
runs = []
for i in range(repeat):
    try:
        ttft, tps, n = once()
        runs.append((ttft, tps))
        print(f"   run {i + 1}: TTFT {ttft:.2f}s · {n} tokens · decode {tps:.2f} tok/s", flush=True)
    except Exception as err:
        print(f"   run {i + 1}: failed: {err}", flush=True)
if runs:
    print(f"   median: TTFT {statistics.median(r[0] for r in runs):.2f}s · decode {statistics.median(r[1] for r in runs):.2f} tok/s")
PY

if [[ -n "${TIMELINE_OUT:-}" ]]; then
  curl -s -m 60 "http://$HOST:$PORT/api/debug/timeline" > "$TIMELINE_OUT"
  echo "==> timeline: $(wc -l < "$TIMELINE_OUT") events in $TIMELINE_OUT"
fi
pull Documents/tsunami-stderr.log "$OUT/stderr.log"
echo "==> done; stderr log: $OUT/stderr.log"
