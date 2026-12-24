#!/bin/bash
# usage: run.sh <codec>
S=$(cd "$(dirname "$0")" && pwd)
H=$(cd "$S/../.." && pwd)/magnitude-inference/target/release/magnitude-harness
c=$1; n=${2:-$1}; rm -rf $S/out-$n
free=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 1500 ] && { echo "STOP: ${free}MB free"; exit 1; }
$H logits --artifacts ${ARTIFACTS:-$S/artifacts.json} --template $S/template.json --output $S/out-$n \
  --kv-codec $c --weight-cap 4000000000 --cache-dir $S/cache --tuning-budget 60 --batch 2 > $S/log-$n.txt 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do f=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$f" -lt 700 ] && { echo "disk low"; kill $pid; }; sleep 5; done
wait $pid; echo "$n exit $?"; ls -la $S/out-$n 2>/dev/null | head
