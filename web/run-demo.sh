#!/usr/bin/env bash
# Launches Tsunami WebGPU + WebNN Core ML ANE Demos in Chrome / Chrome Canary!
# Usage:
#   ./web/run-demo.sh                           # LFM3-1.7B + DFlash2 (WebNN ANE / WebGPU / All-WebNN)
#   ./web/run-demo.sh demos/qwen3-dflash/       # Qwen3-4B + Pure-ANE INT8 DFlash-b16
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8787}"
PAGE="${1:-demo/}"
PROFILE="/tmp/tsunami-webnn-coreml-profile"

CHROME="/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary"
if [[ ! -x "$CHROME" ]]; then
  CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
fi

# Seed Chrome Local State so Core ML WebNN (Pure Apple Neural Engine) is active!
mkdir -p "$PROFILE"
cat > "$PROFILE/Local State" << 'EOF'
{"browser":{"enabled_labs_experiments":["webnn-coreml@1","webnn-coreml-explicit-gpu-or-npu@1","web-machine-learning-neural-network@1"]}}
EOF
MODE_LABEL="Core ML Pure ANE (MLComputeUnitsCPUAndNeuralEngine)"

PORT="$PORT" node "$ROOT/serve.mjs" &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 0.5

echo "Tsunami WebGPU + WebNN ANE Demo ($MODE_LABEL)"
echo "Opening http://localhost:${PORT}/${PAGE} in: $CHROME"
"$CHROME" \
  --enable-unsafe-webgpu \
  --user-data-dir="$PROFILE" \
  "http://localhost:${PORT}/${PAGE}"
