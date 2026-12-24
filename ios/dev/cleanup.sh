#!/usr/bin/env bash
# Frees the regenerable space Tsunami development fills on the Mac:
# GPU shader caches from Magnitude's kernel compiles, Magnitude's Metal cache,
# stale duplicate build artifacts, and leftover test logits. Safe to run any
# time no build or test server is running; everything here is rebuilt on demand.
set -uo pipefail
before=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}')
C="$(getconf DARWIN_USER_CACHE_DIR 2>/dev/null)"
pgrep -f "magnitude-engine --model|magnitude-harness|cargo build|xcodebuild" >/dev/null && { echo "a build or test server is running; not cleaning"; exit 1; }
rm -rf "${C}com.apple.gpuarchiver" ~/Library/Caches/seismic
# Metal's compiled-library cache for command-line tools (the engine CLI/harness).
for d in "${C}"com.apple.metal/*; do [[ -d "$d" && "$(basename "$d")" =~ ^[0-9]+$ ]] && rm -rf "$d"; done
# Older duplicates of the engine's own crates (the newest build of each is kept).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for deps in "$ROOT"/magnitude-inference/target/{release,aarch64-apple-ios/release}/deps; do
  [[ -d "$deps" ]] || continue
  python3 - "$deps" <<'PY'
import collections, os, re, sys
d = sys.argv[1]; groups = collections.defaultdict(list)
for f in os.listdir(d):
    m = re.match(r'^(lib)?([A-Za-z0-9_]+)-([0-9a-f]{16})(\..*)?$', f)
    if m and m.group(2).startswith(('magnitude', 'seismic', 'tsunami')):
        groups[(m.group(2), m.group(4) or '')].append(os.path.join(d, f))
for fs in groups.values():
    fs.sort(key=os.path.getmtime, reverse=True)
    for f in fs[1:]:
        if os.path.getmtime(f) < os.path.getmtime(fs[0]) - 600:
            os.remove(f)
PY
done
find "$ROOT/dev/kv-quality" -name "logits*.f32" -delete 2>/dev/null
after=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}')
echo "freed $(( (after - before) )) MB · $(( after / 1024 )) GB free"
