#!/usr/bin/env bash
# Checks that engine/patches, applied to the pinned upstream commit, gives exactly the
# sources in magnitude-inference/ (which is not in git). --update folds what is missing into
# engine/patches/remaining.patch.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(sed -n 's/^UPSTREAM_COMMIT="\(.*\)"/\1/p' "$root/engine/setup-magnitude.sh")"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
git clone -q --filter=blob:none --no-checkout https://github.com/magnitudedev/magnitude.git "$work/up"
git -C "$work/up" archive "$commit" inference | tar -x -C "$work"
rm -f "$work/inference/rust-toolchain.toml"
skip=(-x target -x ios-bridge -x node_modules -x .DS_Store -x '*.orig')
if [[ "${1:-}" == --update ]]; then
  for step in "" engine-load decode-speed foresee kv-codecs; do
    python3 -B "$root/engine/patches/apply-ios-patches.py" "$work/inference" $step >/dev/null
  done
  mkdir "$work/d"; mv "$work/inference" "$work/d/a"; ln -s "$root/magnitude-inference" "$work/d/b"
  (cd "$work/d"; diff -ru "${skip[@]}" a b || true) | sed -E 's/^(---|\+\+\+) ([^\t]+)\t.*/\1 \2/; /^diff -ru /d' > "$root/engine/patches/remaining.patch"
  echo "remaining.patch: $(grep -c '^--- ' "$root/engine/patches/remaining.patch" || true) files"
  exit
fi
"$root/engine/patches/apply-all.sh" "$work/inference" >/dev/null
diff -rq "${skip[@]}" "$work/inference" "$root/magnitude-inference" && echo "patches give the same sources"
