#!/usr/bin/env bash
# Puts pictures of the app beside their designs: dev/sim/compare.sh OUT.png Design=shot.png ...
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; shift
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
names=(); body=""
for pair in "$@"; do names+=("${pair%%=*}"); cp "${pair#*=}" "$tmp/${#names[@]}.png"; done
(cd "$root/design"; node render.js "$tmp/designs.html" "${names[@]}")
python3 - "$tmp" "${#names[@]}" <<'P'
import re, sys
tmp, n = sys.argv[1], int(sys.argv[2])
s = open(tmp + "/designs.html").read()
parts = re.split(r'(?=<style>)', s)
head, phones = parts[0], parts[1:]
shots = ['<img src="%d.png" style="width:440px;height:956px;border-radius:44px;border:1px solid #3a3a3f">' % (i + 1) for i in range(n)]
open(tmp + "/page.html", "w").write(head.replace("gap:40px", "gap:16px").replace("padding:40px", "padding:10px") + "".join(p + s for p, s in zip(phones, shots)))
P
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --hide-scrollbars --allow-file-access-from-files \
  --user-data-dir="$tmp/chrome" --window-size=$((${#names[@]} * 916 + 20)),980 --screenshot="$out" "file://$tmp/page.html" >/dev/null 2>&1
echo "$out"
