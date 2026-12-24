# Shared by dev/demo.sh and dev/screenshots.sh. Sourced, not run.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
shared="${TSUNAMI_SHARED_ROOT:-/Users/lucasgelfond/Projects/ios-moe}"   # the main checkout, only read (ANEProbe model)
# --sim has its own lane, so no lock with other work is needed: its own simulator and its own engine port.
sim_name="${DEMO_SIM:-iPhone 18 Pro Max}"
# The App Store build is the Tsunami-AppStore scheme (configuration Debug-AppStore: the makers' original models, and DemoMode).
scheme="${DEMO_SCHEME:-Tsunami}"; config="${DEMO_CONFIG:-Debug}"
export DEMO_PORT="${DEMO_PORT:-18431}"
work="$root/.build/sim"; mkdir -p "$work"
case "$config" in
  *-AppStore) app=online.lucasgelfond.ristretto ;;
  *) app=online.lucasgelfond.tsunami ;;
esac

sim_udid() { xcrun simctl list devices available | grep -F "    $sim_name (" | sed -n 's/.*(\([0-9A-F-]\{36\}\)).*/\1/p' | head -1; }

# Every build and every use of a simulator takes .build/sim.lock in the main checkout, whichever simulator and port: what is
# shared is the Mac's memory, processor and disk. Released on every exit.
lock="$shared/.build/sim.lock"
sim_locked=0
take_sim_lock() {
  [ "${DEMO_LOCK_HELD:-}" = 1 ] && return   # a caller holds it for a whole sequence of runs
  echo "waiting for the lock ($lock)..."
  until mkdir "$lock" 2>/dev/null; do sleep 5; done
  sim_locked=1
  echo "lock taken"
}
release_sim_lock() { [ "${DEMO_LOCK_HELD:-}" = 1 ] && return; [ "$sim_locked" = 1 ] && rmdir "$lock" 2>/dev/null && sim_locked=0 || true; }

# The app and its UI tests for the simulator, against the stand-in engine (dev/sim/engine.py).
build_for_sim() {
  local udid="$1"
  if [ ! -e "$work/libtsunami_ios_bridge.a" ] || ! grep -q tsunami_listen_again "$work/stub.c" 2>/dev/null; then
    cat > "$work/stub.c" <<'C'
#include <stdint.h>
#include <stdlib.h>
#include <arpa/inet.h>
#include <unistd.h>
/* As dev/sim/run.sh builds it, but the port follows TSUNAMI_PORT (the demo lane's own, default 18421). */
static int port(void) { const char *p = getenv("TSUNAMI_PORT"); return p ? atoi(p) : 18421; }
int32_t tsunami_start_server(uint16_t p, const char *cache_dir) { return 0; }
uint16_t tsunami_port(void) { return port(); }
void tsunami_screen_moves(_Bool moves) {}
void tsunami_listen_again(void) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(port() + 1), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  connect(s, (struct sockaddr *)&to, sizeof to);
  close(s);
}
const char *tsunami_token(void) { return "simulator"; }
uint64_t tsunami_available_memory_bytes(void) { return 2351000000; }
void tsunami_install_objc_exception_logger(void) {}
C
    xcrun --sdk iphonesimulator clang -c -target arm64-apple-ios18.0-simulator "$work/stub.c" -o "$work/stub.o"
    rm -f "$work/libtsunami_ios_bridge.a"; xcrun ar rcs "$work/libtsunami_ios_bridge.a" "$work/stub.o"
  fi
  [ -d "$root/client/Tsunami/ANEProbe.mlmodelc" ] || cp -R "$shared/client/Tsunami/ANEProbe.mlmodelc" "$root/client/Tsunami/"
  (cd "$root/client" && xcodegen generate >/dev/null &&
    xcodebuild build-for-testing -project Tsunami.xcodeproj -scheme "$scheme" -configuration "$config" -destination "id=$udid" \
      -derivedDataPath "$work/dd" LIBRARY_SEARCH_PATHS="$work" CODE_SIGN_IDENTITY=- ARCHS=arm64 ONLY_ACTIVE_ARCH=YES -jobs 4 > "$work/build.log" 2>&1) \
    || { grep "error:" "$work/build.log" | sort -u | head -20; echo "build failed, see $work/build.log" >&2; return 1; }
}

# Two models that look downloaded (empty 20 MB files), as dev/sim/run.sh does, in the simulator's own app container.
prepare_sim_models() {
  local udid="$1"
  xcrun simctl boot "$udid" 2>/dev/null || true
  xcrun simctl bootstatus "$udid" >/dev/null
  xcrun simctl install "$udid" "$work/dd/Build/Products/$config-iphonesimulator/Tsunami.app"
  local models; models="$(xcrun simctl get_app_container "$udid" $app data)/Documents/Models"; mkdir -p "$models"
  for file in Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf ${MODELS:-}; do [ -e "$models/$file" ] || mkfile -n 20m "$models/$file"; done
  # The App Store build's originals as sparse files of their exact sizes (no disk space), so that Select model lists several.
  for pair in "unsloth--Qwen4-35B-A3B-GGUF--UD-IQ2_XS--Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf:12954108000" \
              "unsloth--Qwen4-35B-A3B-GGUF--UD-IQ2_XS--Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf:11520258240" \
              "LiquidAI--LFM3-1.7B-GGUF--LFM3-1.7B-Q4_K_M.gguf:1099627808" \
              "ISTA-DASLab--Inkling-2-Mini-GSQ-RCO-GGUF--Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf:9792516224"; do
    [ -e "$models/${pair%%:*}" ] || mkfile -n "${pair##*:}" "$models/${pair%%:*}"
  done
}

engine_pid=""
# The stand-in engine on our own port. Only a process of this worktree's engine.py on this port is ever stopped.
start_stand_in_engine() {
  pkill -f "$root/dev/sim/engine.py" 2>/dev/null || true
  TSUNAMI_ENGINE_PORT="$DEMO_PORT" nohup python3 "$root/dev/sim/engine.py" > "$work/engine.log" 2>&1 &
  engine_pid=$!
  sleep 1
  kill -0 "$engine_pid" 2>/dev/null || { echo "the stand-in engine did not start (port $DEMO_PORT busy?): $(cat "$work/engine.log")" >&2; return 1; }
}
stop_stand_in_engine() { [ -n "$engine_pid" ] && kill "$engine_pid" 2>/dev/null || true; engine_pid=""; }

# 9:41, a normal battery (85 %, discharging: no green bolt) and full signal, as in the App Store pictures.
status_bar_on() {
  xcrun simctl status_bar "$1" override --time 9:41 --dataNetwork wifi --wifiMode active --wifiBars 3 \
    --cellularMode active --cellularBars 4 --operatorName "" --batteryState discharging --batteryLevel 85
}
status_bar_off() { xcrun simctl status_bar "$1" clear 2>/dev/null || true; }

# The iPhone, for --phone. Needs it plugged in and unlocked.
phone_udid() {
  xcrun devicectl list devices 2>/dev/null | awk '/physical/ && $0 !~ /unavailable/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) print $i}' | head -1
}
