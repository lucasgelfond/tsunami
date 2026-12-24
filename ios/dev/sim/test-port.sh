#!/usr/bin/env bash
# A run's stand-in has ports of its own: a holder that is not this run's stand-in is refused and named, and two runs
# with different ids have both their stand-ins up at once, each ended on its own. Starts no simulator.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run="$root/dev/sim/run.sh"
fail=0
check() { if [ "$2" = "ok" ]; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
up() { [ -n "$(lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null)" ]; }
a=26001; b=26101
for port in $a $b; do up $port && { echo "port $port is busy"; exit 2; }; done
cleanup() { RUN=porttest-a PORT=$a "$run" down; RUN=porttest-b PORT=$b "$run" down; kill $foreign 2>/dev/null; rm -rf "$root/.build/sim-porttest-a" "$root/.build/sim-porttest-b"; }
trap cleanup EXIT

# A foreign holder is refused, named, and left running.
python3 -m http.server $a --bind 127.0.0.1 >/dev/null 2>&1 & foreign=$!
sleep 1
out="$(RUN=porttest-a PORT=$a "$run" engine 2>&1)"; code=$?
[ $code -ne 0 ] && check "a foreign holder makes the stand-in refuse to start" ok || check "a foreign holder makes the stand-in refuse to start" no
case "$out" in *"http.server"*) check "the holder is named" ok ;; *) check "the holder is named" no ;; esac
kill -0 $foreign 2>/dev/null && check "the foreign holder is left alone" ok || check "the foreign holder is left alone" no
kill $foreign 2>/dev/null; wait $foreign 2>/dev/null; sleep 0.5

# Two runs at once, each ended on its own.
RUN=porttest-a PORT=$a "$run" engine >/dev/null 2>&1; RUN=porttest-b PORT=$b "$run" engine >/dev/null 2>&1
up $a && up $b && check "two stand-ins are up at once" ok || check "two stand-ins are up at once" no
for door in $((a+1)) $((a+30)) $((b+1)); do up $door && check "its other doors are up ($door)" ok || check "its other doors are up ($door)" no; done
RUN=porttest-a PORT=$a "$run" down
up $a && check "down ends the stand-in of its run" no || check "down ends the stand-in of its run" ok
up $b && check "and leaves the other run's alone" ok || check "and leaves the other run's alone" no
curl -s "http://127.0.0.1:$b/sim/log" | grep -q "\[" && check "which still answers" ok || check "which still answers" no
exit $fail
