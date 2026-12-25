#!/usr/bin/env bash
# The app in the simulator, against engine.py (the real engine only runs on an iPhone), and the tests, in tiers.
#
#   dev/sim/run.sh unit                  the pure logic on the Mac, no simulator: `swift test` in client/ (seconds)
#   dev/sim/run.sh smoke                 the 11 UI tests that cover the app's main paths (about 5 minutes)
#   dev/sim/run.sh test [Class[/test]...]  the UI tests named (a class, or Class/test); none named: all but the slow group
#   dev/sim/run.sh full                  every UI test but the slow group, then `unit`
#   dev/sim/run.sh slow                  only the slow group: the security probes and the streaming-cost tests
#   dev/sim/run.sh build                 build for testing (once; every run after it only tests) and install on this run's simulator
#   dev/sim/run.sh open [NAME=VALUE]     open the app, with launch variables (TSUNAMI_SCREEN=attach)
#   dev/sim/run.sh shot FILE.png         a picture of the screen
#   dev/sim/run.sh engine                start this run's stand-in only (for a person trying the app)
#   dev/sim/run.sh down                  end this run's stand-in only
#   dev/sim/run.sh stop                  end this run's stand-in and shut its simulator down
#   dev/sim/run.sh clean                 stop, and delete this run's simulator and its work folder
#
# A run is its own: RUN=<id> (default: the worktree's name) names its simulator (tsunami-<id>, made on first use), its
# stand-in's ports (PORT=<n>, else from the id: <n>, <n>+1 ... <n>+30, see engine.py), its work folder .build/sim-<id>,
# its result bundle and its process ids. Two runs with different ids test at once. The build is the worktree's, shared
# by its runs (CONFIG=Debug-AppStore SCHEME=Tsunami-AppStore: the App Store build).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
config="${CONFIG:-Debug}"; scheme="${SCHEME:-Tsunami}"
case "$config" in *-AppStore) app=online.lucasgelfond.tsunami ;; *) app=online.lucasgelfond.tsunami.dev ;; esac
run="${RUN:-$(basename "$root")}"; run="${run//[^A-Za-z0-9_-]/-}"
build="$root/.build/sim"                 # what is built: shared by the runs of this worktree
work="$root/.build/sim-$run"             # what a run writes: its logs, result bundle, stand-in and certificate
mkdir -p "$build" "$work"
# Ports: PORT, or twenty-odd thousand and a number that the run's name gives, in steps of 40 (the stand-in uses PORT .. PORT+30).
port="${PORT:-$((20000 + $(printf %s "$run" | cksum | cut -d' ' -f1) % 400 * 40))}"
export TSUNAMI_ENGINE_PORT="$port"
doors=("$port" "$((port+1))" "$((port+22))" "$((port+29))" "$((port+30))")

# The tests of the smoke tier: one for each main path.
smoke=(ChatModelTests/testNewSessionPicksItsModelAndKeepsIt ChatModelTests/testGoesOnMidAnswerAfterTheBackground
  ChatModelTests/testAFileIsAskedAboutBeforeItIsWritten WritingCardTests/testTextStreamsInBeforeTheCallIsWhole
  WritingCardTests/testScrollingUpStaysAndBackAtTheEndFollowsAgain ArtifactTests/testAnHtmlFileCanBePlayedFullScreen
  ArtifactTests/testASecurePageGetsMotionWithoutAQuestion SidebarTests/testFlickOpensAndCloses
  ChatModelTests/testTheRingChangesColorWhenTheContextFills ToolTests/testCodeIsShownAskedAndRun
  ReachTests/testAMessageAfterTheSocketsWentIsAnsweredWithoutALoad)
# The slow group: the security probes (each waits for a page's own run) and the streaming-cost measurements. For changes
# to the engine, the page rules or the streaming; not for every edit.
slow=(ArtifactTests/testThePageCannotReachTheEngineOrTheLocalNetwork ArtifactTests/testTheProbeWorksWhenTheDefencesAreOff
  ArtifactTests/testTheTlsProbeWorksWhenTheDefencesAreOff ArtifactTests/testTheRulesStopLiteralAddresses
  ArtifactTests/testWhatTheRulesAloneDoOverTls ArtifactTests/testTheProxyAloneStopsNamesAndRedirects
  ArtifactTests/testBothDefencesTogetherStopEverything ArtifactTests/testAPageThatLoopsCannotReachThisPhoneWhileItIsLetGo
  ArtifactTests/testWebRtcCannotReachThisPhoneOrTheLan ChatModelTests/testStreamingCostAtFiveTokensASecond
  ChatModelTests/testStreamingCostAtFortyFiveTokensASecond ChatModelTests/testStreamingCostOfAVeryLongReply)

# This run's simulator: PHONE=<udid>, else the device tsunami-<run>, made like the first iPhone Pro Max on first use.
phone_for() {
  if [ -n "${PHONE:-}" ]; then echo "$PHONE"; return; fi
  local name="tsunami-$run" id
  id="$(xcrun simctl list devices available | sed -n "s/^ *$name (\([0-9A-F-]*\)).*/\1/p" | head -1)"
  if [ -z "$id" ]; then
    local made
    made="$(xcrun simctl list -j devices available | python3 -c '
import json,sys,re
d=json.load(sys.stdin)["devices"]
for runtime,devs in d.items():
    for x in devs:
        if re.fullmatch(r"iPhone 1[67] Pro Max",x["name"]): print(runtime, x["deviceTypeIdentifier"]); sys.exit()
')"
    [ -n "$made" ] || { echo "run.sh: no iPhone 16/17 Pro Max simulator to copy" >&2; exit 1; }
    id="$(xcrun simctl create "$name" "${made#* }" "${made%% *}")"
  fi
  echo "$id"
}

# The stand-in: started afresh on this run's ports, ended by its own process id.
pidfile="$work/engine.pid"
down() {
  if [ -f "$pidfile" ]; then
    local pid; pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || break; sleep 0.3; done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  fi
}
engine() {
  down
  local door holder
  for door in "${doors[@]}"; do
    holder="$(lsof -nP -i":$door" -sTCP:LISTEN -t 2>/dev/null | head -1 || true)"
    if [ -n "$holder" ]; then
      echo "run.sh: port $door is held by a process that is not this run's stand-in (RUN=$run); not touching it, use another RUN or PORT:" >&2
      ps -o pid,lstart,command -p "$holder" >&2
      exit 1
    fi
  done
  TSUNAMI_LAN="$(ipconfig getifaddr en0 2>/dev/null || true)" TSUNAMI_TLS_DIR="$work/tls" nohup python3 "$root/dev/sim/engine.py" "$@" >"$work/engine.log" 2>&1 &
  local mine=$!
  disown "$mine" 2>/dev/null || true
  echo "$mine" > "$pidfile"
  for _ in $(seq 1 20); do
    [ "$(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null | head -1 || true)" = "$mine" ] && return 0
    kill -0 "$mine" 2>/dev/null || break
    sleep 0.25
  done
  echo "run.sh: the stand-in did not come up on port $port:" >&2
  tail -5 "$work/engine.log" >&2
  down; exit 1
}

# What is built, and whether it is current: the stand-in library, the project, and the build for testing.
stale() {
  [ -f "$build/built.stamp" ] || return 0
  [ -n "$(find "$root/client/Tsunami" "$root/client/UITests" "$root/client/project.yml" "$root/profile" "$root/optim" -type f \( -name '*.swift' -o -name '*.m' -o -name '*.h' -o -name '*.yml' -o -name '*.plist' -o -name '*.xcassets' \) -newer "$build/built.stamp" 2>/dev/null | head -1)" ]
}
stub() {
  cat > "$build/stub.c" <<'C'
#include <stdint.h>
#include <stdlib.h>
#include <arpa/inet.h>
#include <unistd.h>
/* The stand-in's port, from TSUNAMI_ENGINE_PORT (a run's own: run.sh and the tests pass it on); else the first ones. */
static int base(void) { const char *v = getenv("TSUNAMI_ENGINE_PORT"); int n = v ? atoi(v) : 0; return n > 0 ? n : 18421; }
int32_t tsunami_start_server(uint16_t port, const char *cache_dir) { return 0; }
uint16_t tsunami_port(void) { return (uint16_t)base(); }
void tsunami_screen_moves(_Bool moves) {}
/* Tells the stand-in, as a connection to the port beside its own. */
void tsunami_listen_again(void) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons((uint16_t)(base() + 1)), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  connect(s, (struct sockaddr *)&to, sizeof to);
  close(s);
}
const char *tsunami_token(void) { return "simulator"; }
uint64_t tsunami_available_memory_bytes(void) { return 2000000000; }
void tsunami_install_objc_exception_logger(void) {}
C
  xcrun --sdk iphonesimulator clang -c -target arm64-apple-ios18.0-simulator "$build/stub.c" -o "$build/stub.o"
  rm -f "$build/libtsunami_ios_bridge.a"; xcrun ar rcs "$build/libtsunami_ios_bridge.a" "$build/stub.o"
}
# Build for testing, once for all the runs of this worktree (a second run that comes while one builds waits for it).
compile() {
  local wait=0
  until mkdir "$build/build.lock" 2>/dev/null; do
    # A build that was ended in the middle leaves its lock: after ten minutes it is not a build any more.
    [ -n "$(find "$build/build.lock" -maxdepth 0 -mmin +10 2>/dev/null)" ] && rmdir "$build/build.lock" 2>/dev/null || true
    sleep 2; wait=$((wait+2)); [ $wait -gt 900 ] && { echo "run.sh: a build has held $build/build.lock for fifteen minutes" >&2; exit 1; }
  done
  trap 'rmdir "$build/build.lock" 2>/dev/null || true' EXIT
  if stale; then
    local started; started="$(date +%s)"
    stub
    cd "$root/client"; xcodegen generate >/dev/null
    # CACHE: the compilation cache, shared by every worktree (see the build notes in dev/sim/README or SPEC).
    xcodebuild build-for-testing -project Tsunami.xcodeproj -scheme "$scheme" -configuration "$config" \
      -destination "generic/platform=iOS Simulator" -derivedDataPath "$build/dd" ARCHS=arm64 ONLY_ACTIVE_ARCH=NO \
      LIBRARY_SEARCH_PATHS="$build" CODE_SIGNING_ALLOWED=NO CODE_SIGN_IDENTITY=- -jobs 4 -showBuildTimingSummary ${CACHE_ARGS:-} \
      > "$build/build.log" 2>&1 || { grep "error:" "$build/build.log" | sort -u | head -20; rmdir "$build/build.lock"; trap - EXIT; exit 1; }
    touch "$build/built.stamp"
    echo "built in $(( $(date +%s) - started )) s"
  fi
  rmdir "$build/build.lock" 2>/dev/null || true; trap - EXIT
}
# This run's simulator: booted, the app on it and two models that look downloaded, the stand-in's certificate trusted.
prepare() {
  local phone="$1"
  xcrun simctl boot "$phone" 2>/dev/null || true
  xcrun simctl bootstatus "$phone" >/dev/null
  xcrun simctl install "$phone" "$build/dd/Build/Products/$config-iphonesimulator/Tsunami.app"
  local models; models="$(xcrun simctl get_app_container "$phone" $app data)/Documents/Models"; mkdir -p "$models"
  # The tests start from one downloaded model, whatever was tried before.
  find "$models" -type f ! -name Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf -delete
  for file in Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf ${MODELS:-}; do [ -e "$models/$file" ] || mkfile -n 20m "$models/$file"; done
  # A certificate only the simulator trusts, for the stand-in's https side.
  local tls="$work/tls"; mkdir -p "$tls"
  if [ ! -f "$tls/srv.pem" ]; then
    openssl req -x509 -newkey rsa:2048 -nodes -keyout "$tls/ca.key" -out "$tls/ca.pem" -days 30 -subj "/CN=Tsunami test CA" >/dev/null 2>&1
    openssl req -newkey rsa:2048 -nodes -keyout "$tls/srv.key" -out "$tls/srv.csr" -subj "/CN=lvh.me" >/dev/null 2>&1
    printf 'subjectAltName=DNS:lvh.me,DNS:localtest.me,DNS:localhost,IP:127.0.0.1\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n' > "$tls/ext"
    openssl x509 -req -in "$tls/srv.csr" -CA "$tls/ca.pem" -CAkey "$tls/ca.key" -CAcreateserial -out "$tls/srv.pem" -days 30 -extfile "$tls/ext" >/dev/null 2>&1
  fi
  xcrun simctl keychain "$phone" add-root-cert "$tls/ca.pem" 2>/dev/null || true
}

unit() {
  cd "$root/client"
  local started log="$work/unit.log"; started="$(date +%s)"
  swift test > "$log" 2>&1 || { grep -E "error:" "$log" | sed "s#$root/##" | sort -u | head -30; echo "UNIT TESTS FAILED; see $log" >&2; return 1; }
  grep -E "Executed [0-9]+ tests" "$log" | tail -1
  echo "unit: $(( $(date +%s) - started )) s"
}

# The UI tests, by what they are given (a class or Class/test each; none: all), and what to leave out.
uitests() {
  local skip=("$1"); shift
  local only=() names=() leave=()
  for name in "$@"; do
    [[ "$name" =~ ^[A-Za-z0-9_]+(/[A-Za-z0-9_]+)?$ ]] || { echo "run.sh: not a test class or Class/test: $name" >&2; exit 2; }
    only+=(-only-testing:"TsunamiUITests/$name"); names+=("$name")
  done
  if [ "${skip[0]}" = skip-slow ] && [ ${#names[@]} -eq 0 ]; then for name in "${slow[@]}"; do leave+=(-skip-testing:"TsunamiUITests/$name"); done; fi
  phone="$(phone_for)"
  compile
  prepare "$phone"
  engine
  trap 'down; xcrun simctl shutdown "$phone" 2>/dev/null || true' EXIT
  # Fixes to leave out (TSUNAMI_UNFIX=a,b), passed on to the tests and the app they start.
  [ -n "${TSUNAMI_UNFIX:-}" ] && export TEST_RUNNER_TSUNAMI_UNFIX="$TSUNAMI_UNFIX"
  export TEST_RUNNER_TSUNAMI_ENGINE_PORT="$port"
  # This run's copy of the test plan, beside the original (its paths are relative to it), with the run's port and fixes in
  # the environment of the runner: the tests read their stand-in's port from it.
  local xctestrun="$build/dd/Build/Products/run-$run.xctestrun"
  cp "$(ls -t "$build"/dd/Build/Products/Tsunami*.xctestrun | head -1)" "$xctestrun"
  for key in EnvironmentVariables TestingEnvironmentVariables; do
    plutil -extract "TsunamiUITests.$key" xml1 -o /dev/null "$xctestrun" 2>/dev/null || plutil -insert "TsunamiUITests.$key" -dictionary "$xctestrun"
    plutil -replace "TsunamiUITests.$key.TSUNAMI_ENGINE_PORT" -string "$port" "$xctestrun"
    [ -n "${TSUNAMI_UNFIX:-}" ] && plutil -replace "TsunamiUITests.$key.TSUNAMI_UNFIX" -string "$TSUNAMI_UNFIX" "$xctestrun"
  done
  rm -rf "$work/result.xcresult"
  local started; started="$(date +%s)"
  cd "$root/client"
  xcodebuild test-without-building -xctestrun "$xctestrun" -destination "platform=iOS Simulator,id=$phone" -derivedDataPath "$build/dd" \
    -resultBundlePath "$work/result.xcresult" ${only[@]+"${only[@]}"} ${leave[@]+"${leave[@]}"} > "$work/test.log" 2>&1 || true
  grep -E "error:|Test Case .*(passed|failed)|Executed .* tests" "$work/test.log" | sed "s#$root/##" | sort -u | head -80 || true
  echo "ui tests: $(( $(date +%s) - started )) s (RUN=$run port=$port, log $work/test.log)"
  # No test run is no result, and a class or test that was named and ran nothing is none either.
  grep -qE "Test Case .*(passed|failed)" "$work/test.log" || { echo "NO TEST RAN (${*}); see $work/test.log" >&2; return 1; }
  for name in ${names[@]+"${names[@]}"}; do
    pattern="Test Case '-\[TsunamiUITests\.${name%%/*} ${name#*/}"; [[ "$name" == */* ]] || pattern="Test Case '-\[TsunamiUITests\.${name} "
    grep -qE "$pattern" "$work/test.log" || { echo "NO TEST RAN for $name; see $work/test.log" >&2; return 1; }
  done
  ! grep -qE "Test Case .* failed" "$work/test.log"
}

case "${1:-}" in
unit) unit ;;
smoke) uitests all "${smoke[@]}" ;;
test) uitests skip-slow "${@:2}" ;;
slow) uitests all "${slow[@]}" ;;
full) uitests skip-slow && unit ;;
build) compile; phone="$(phone_for)"; prepare "$phone"; echo built ;;
engine) engine ;;
open)
  phone="$(phone_for)"; compile; prepare "$phone"; engine
  shift; for pair in "$@"; do export "SIMCTL_CHILD_$pair"; done
  export SIMCTL_CHILD_TSUNAMI_ENGINE_PORT="$port"
  xcrun simctl launch --terminate-running-process "$phone" $app ;;
shot) xcrun simctl io "$(phone_for)" screenshot "$2" >/dev/null 2>&1 ;;
down) down ;;
stop) down; xcrun simctl shutdown "$(phone_for)" 2>/dev/null || true ;;
clean) down; if [ -z "${PHONE:-}" ]; then xcrun simctl shutdown "tsunami-$run" 2>/dev/null || true; xcrun simctl delete "tsunami-$run" 2>/dev/null || true; fi; rm -rf "$work" ;;
*) sed -n 2,20p "$0"; exit 1 ;;
esac
