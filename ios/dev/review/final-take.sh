#!/bin/zsh
# The whole recording sequence: waits for the iPhone, turns Low Power Mode off, finds a page prompt the small model always
# manages (kept in prompt.txt for the next try), checks for Wi-Fi, records. Ends with TAKE COMPLETE, or a line saying what is missing.
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer; M=$(cd "$(dirname "$0")/../../../../.." && pwd); D="${UDID:?set UDID}"
R=$M/.build/review-recording; LOCK=$M/.build/recording.lock
cd $M/.build/wt/review || exit 1
trap 'rm -f $LOCK' EXIT
ready(){ idevice_id -l | grep -q $D && xcrun devicectl device info lockState --device $D 2>/dev/null | grep -q "passcodeRequired: false"; }
T=(xcodebuild test-without-building -project Tsunami.xcodeproj -scheme Tsunami-Review -configuration Release-AppStore -destination platform=iOS,id=$D -derivedDataPath $M/.build/dd-review-test -allowProvisioningUpdates ${DEVELOPMENT_TEAM:+DEVELOPMENT_TEAM=$DEVELOPMENT_TEAM} APP_BUNDLE_ID=online.lucasgelfond.ristretto.review)
# run <test> <log>: one test on the phone, again until iOS lets it start
run(){ for i in $(seq 1 200); do until ready; do rm -f $LOCK; sleep 5; done; date +%s > $LOCK
  (cd client; $T -only-testing:TsunamiUITests/$1 > $2 2>&1); grep -q "Test Case.*\(passed\|failed\)" $2 && return
  grep -q "device is locked" $2 && echo "the iPhone was locked ($i)" || echo "no permission yet ($i): confirm with Face ID"; done; }
bash dev/review.sh build 2>&1 | tail -1 | grep -q "^built" || { echo "BUILD FAILED"; exit 1; }
echo "WAITING FOR THE IPHONE"; until ready; do sleep 5; done; echo "IPHONE READY"
run LowPowerModeTests/testTurnLowPowerModeOff $R/lowpower.log; grep -hE "^LOWPOWER|error: -" $R/lowpower.log | cut -c1-200 | tail -2
P=$(cat $R/prompt.txt 2>/dev/null)
if [ -z "$P" ]; then
  echo "TESTING PROMPTS"; run ReviewRecordingTests/testPromptsForAPage $M/.build/prompts.log
  grep -E "^REVIEW-(PROMPT|SPOILED|NETWORK|LOWPOWER|KEYBOARD)|error: -" $M/.build/prompts.log | cut -c1-260
  P=$(python3 -I - $M/.build/prompts.log <<'P'
import re,sys
r={}
for l in open(sys.argv[1],errors="ignore"):
    m=re.match(r'REVIEW-PROMPT (\d+) s, finished (\w+), file card (\w+), test run "([^"]*)": (.*)',l)
    if m: r.setdefault(m[5].strip(),[]).append((m[2]=="true" and m[3]=="true" and m[4]=="Ran without errors",int(m[1])))
good=[(sum(t for _,t in v)/len(v),k) for k,v in r.items() if len(v)>1 and all(ok for ok,_ in v)]
print(min(good)[1] if good else "")
P
  ); grep -q "Test Case.*passed" $M/.build/prompts.log || { echo "PROMPT TEST DID NOT FINISH"; exit 1; }
  [ -n "$P" ] || { echo "NO PROMPT WORKED EVERY TIME"; exit 1; }
  echo "$P" > $R/prompt.txt
fi
echo "PROMPT: $P"
# ONLY_PROMPTS=1: stop here, to look at the status bar in the test's own video before recording.
[ -n "${ONLY_PROMPTS:-}" ] && { echo "PROMPTS DONE"; exit 0; }
run ReviewRecordingTests/testConditions $R/conditions.log; grep -hE "^REVIEW-(NETWORK|LOWPOWER)" $R/conditions.log
grep -q "^REVIEW-NETWORK wifi" $R/conditions.log || { echo "NEEDS WI-FI ON THE IPHONE"; exit 1; }
[ "$(curl -s -o /dev/null -m 12 -w '%{http_code}' https://huggingface.co)" = 200 ] || { echo "HUGGING FACE IS NOT REACHABLE"; exit 1; }
echo "RECORDING"; TEST_RUNNER_PAGE_PROMPT="$P" caffeinate -dis bash dev/review.sh record 2>&1 | tail -3
grep -q "Test Case.*passed" $R/run.log && grep -q "finished ok" $R/rec.log && echo "TAKE COMPLETE" || echo "TAKE FAILED"
