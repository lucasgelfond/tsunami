<p align="center">
  <img alt="tsunami" src="assets/hero-banner.svg" width="320">
</p>

Tsunami is a [Magnitude](https://github.com/magnitudedev/magnitude)-based inference engine for **WebGPU**, **WebNN**, **Core ML / Apple Neural Engine**, and **iOS (`aarch64-apple-ios`)** applications. It takes advantage of Magnitude's MoE expert streaming architecture, GGUF parsing, tokenization, and wide model family support; this package provides alternate execution backends and the infrastructure to compile Magnitude's crates to WebAssembly, macOS, and iOS targets.

---

## Demo

Side-by-side real-time 2-stream comparison running **LFM 3 1.7B** (`Q4_0`) + **DFlash2** in Chrome Canary on Apple Silicon (recorded sequentially with zero GPU contention — see [`demo/`](./demo/)):

<p align="center">
  <a href="demo/lfm3-2stream-3way-comparison.mp4">
    <img alt="LFM 3 1.7B 2-stream 3-way comparison: ONNXRuntime WebGPU vs Tsunami WebGPU DFlash2 vs Tsunami WebNN ANE DFlash2" src="assets/demo-lfm3-preview.gif" width="900">
  </a>
</p>

- **Full HD MP4 — LFM 3 1.7B (2 concurrent streams):** [`demo/lfm3-2stream-3way-comparison.mp4`](./demo/lfm3-2stream-3way-comparison.mp4)
- **Full HD MP4 — Nanbeige 4.3 3B (2 concurrent streams, looped 22×2):** [`demo/nanbeige-2stream-3way-comparison.mp4`](./demo/nanbeige-2stream-3way-comparison.mp4)

| Model (2 concurrent streams) | Baseline (no drafter) | Tsunami `WebGPU` + `WebGPU` DFlash2 | Tsunami `WebGPU` + `WebNN` ANE DFlash2 |
| :--- | ---: | ---: | ---: |
| **LFM 3 1.7B** | 84.8 tok/s *(ONNXRuntime WebGPU)* | 104.4 tok/s (**+23.1%**) | **118.0 tok/s** (**+39.2%** vs base · **+13.0%** vs WebGPU drafter) |
| **Nanbeige 4.3 3B** | 18.8 tok/s *(WebGPU baseline)* | 32.2 tok/s (**+71.3%**) | **35.1 tok/s** (**+86.7%** vs base · **+9.0%** vs WebGPU drafter) |

In continuous 2-stream batching, WebNN dispatches the DFlash2 drafter to the Apple Neural Engine (`6.7–7.1 ms` on LFM 3, `15.8 ms` on Nanbeige) in parallel with WebGPU target verification (`29.3 ms` / `107.7 ms`), hiding 100% of draft latency behind GPU verify.

---

## Vendored Magnitude Patches

This package relies on a few upstream changes to Magnitude that are pending review. For now, they live in [`patches/magnitude/`](./patches/magnitude/README.md) and we pin to a `main` Magnitude commit (`3ba3f7b`, periodically updated). Eventually, we hope to upstream these and keep Tsunami as pure standalone leaf backends with zero vendored Magnitude code:

- `0001` ([PR #646](https://github.com/magnitudedev/magnitude/pull/646)) — SentencePiece score-BPE tokenizer for Nanbeige 4.3 (`magnitude-chat`)
- `0002` ([PR #647](https://github.com/magnitudedev/magnitude/pull/647)) — Nanbeige looped-Llama architecture (`magnitude-family-llama`)
- `0003` ([PR #814](https://github.com/magnitudedev/magnitude/pull/814)) — `ExternalDrafter` seam for Core ML / ANE / WebNN drafters (`magnitude-generation`)
- `0004` — `seismic-io` `wasm32` fallback stubs so all 12+ Magnitude model families + DFlash compile to `wasm32-unknown-unknown`
- `0005` — feature-gate native-only C++ templates/grammar in `magnitude-chat` and switch `tokenizers` to pure-Rust `fancy-regex` on `wasm32`
- `0006` — iOS (`aarch64-apple-ios`) Metal target, `os_proc_available_memory()` jetsam budget, CUDA/Vulkan strip, Apple QoS split, GPU/timeline telemetry, and background `cut_off()` / token continuation
- `0007` — parametric affine KV cache codecs (`K8/K4/K2 × V8/V4/V2`) in Metal attention kernels
- `0008` — cross-layer MoE SSD expert prefetch (`Prefetch::foresee`)

```bash
# 1. Populate vendor/magnitude (pinned commit + patches 0001-0008)
./patches/magnitude/apply.sh

# 2. Build Magnitude's real family registry + tokenizer + Jinja chat templates to WASM
npm run build:wasm
```

---

## To use in WebGPU

Tsunami streams GGUF files of any size (including >2 GiB models via HTTP Range chunks), recognizes the model family & builds the tokenizer via Magnitude WASM (`crates/tsunami-magnitude-wasm`), and runs quantized WGSL kernels on WebGPU:

```ts
import { createTsunamiRuntime } from '@tsunami/web/runtime';

const runtime = await createTsunamiRuntime({
  target: '/models/LFM3-1.7B-QAD-Q4_0.gguf',
  draft: '/models/LFM3-1.7B-DFlash2.safetensors', // optional DFlash / DFlash2 drafter
  draftBackend: 'webgpu',                          // 'auto' | 'webnn' | 'webgpu' | 'none'
  numStreams: 2,                                   // 2 enables continuous GPU || draft overlap
});

const result = await runtime.generate('Write a Python binary search tree.', {
  maxNewTokens: 256,
  onToken: ({ text }) => console.log(text),
});
console.log(`${result.tokPerSec.toFixed(1)} tok/s`, result.text);
```

---

## To use with WebNN (Apple Neural Engine / NPU in Chrome)

WebNN support is still rolling out and currently requires **Chrome Canary** for Core ML / ANE acceleration. You can track operator and backend support on the W3C's [WebNN Implementation Status](https://webmachinelearning.github.io/webnn-status/) page.

To run the WebNN ANE drafter in Chrome Canary, enable these flags in `chrome://flags` and restart:

- `chrome://flags/#web-machine-learning-neural-network` → **Enabled**
- `chrome://flags/#webnn-coreml` → **Enabled** *(macOS)*
- `chrome://flags/#webnn-coreml-explicit-gpu-or-npu` → **Enabled** *(macOS — allows explicit `deviceType: 'npu'` routing to ANE)*

Then pass `draftBackend: 'webnn'` (or `'auto'`, which uses WebNN ANE when available and falls back to WebGPU):

```ts
const runtime = await createTsunamiRuntime({
  target: '/models/LFM3-1.7B-QAD-Q4_0.gguf',
  draft: '/models/LFM3-1.7B-DFlash2.safetensors',
  draftBackend: 'webnn',
  webnnQuantize: 'int8', // INT8 weights on ANE (~7 ms/block on Apple Silicon)
  numStreams: 2,
});
```

---

## To use on the Apple Neural Engine (Core ML / Native Rust & iOS)

On macOS and iOS (`aarch64-apple-darwin` / `aarch64-apple-ios`), Tsunami provides a unified Apple Neural Engine crate ([`crates/tsunami-ane`](./crates/tsunami-ane) — App Store-safe public Core ML by default on macOS + iOS, with optional macOS-only `ane-native` MIL dispatch), a Magnitude `ExternalDrafter` bridge ([`crates/tsunami-magnitude`](./crates/tsunami-magnitude)), and a backend-only iOS staticlib/rlib crate ([`crates/tsunami-ios`](./crates/tsunami-ios)) combining Magnitude's iOS Metal engine + Core ML ANE + jetsam/watchdog telemetry:

```rust
use tsunami_ane::{CoreMlAneDrafter, CoreMlDrafterConfig};
use tsunami_magnitude::{TsunamiMagnitudeDrafter, make_external_draft_method};

// Load a compiled DFlash / DFlash2 .mlpackage on Apple Neural Engine
let coreml = CoreMlAneDrafter::load(CoreMlDrafterConfig {
    model_path: "models/LFM3-1.7B-DFlash2.mlpackage".into(),
    draft_width: 16,
    ..Default::default()
})?;

// Plug into Magnitude's speculative verifier via PR #814's ExternalDrafter trait
let drafter = TsunamiMagnitudeDrafter::new(coreml, /* num_taps */ 5);
let method = make_external_draft_method(drafter);
```

To test native Core ML ANE parity, Magnitude integration, and iOS cross-compilation:

```bash
# Test native Core ML ANE compilation & f32 numerical parity
cargo test -p tsunami-ane

# Test the Magnitude ExternalDrafter + Core ML ANE bridge
cargo test --manifest-path crates/tsunami-magnitude/Cargo.toml

# Verify the backend-only iOS target (Magnitude Metal + Core ML ANE)
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  IPHONEOS_DEPLOYMENT_TARGET=18.0 \
  cargo check --manifest-path crates/tsunami-ios/Cargo.toml --target aarch64-apple-ios
```

---

## Development & Benchmarks

```bash
# Typecheck + Node/WASM unit tests (tests real Magnitude family registry + tokenizers in WASM)
npm run typecheck
npm test

# Run all standalone Rust workspace tests (core, gguf, cache, scheduler, webgpu, ane, seismic-compat)
cargo test --workspace

# Start local dev server (with COOP/COEP + HTTP Range streaming for >2 GiB GGUFs)
npm run dev
# Open http://localhost:8787/demo/

# Record sequential 3-way comparison videos with Playwright + ffmpeg
node web/bench-video.mjs --model=lfm3 --streams=2 --prompts=4
node web/bench-video.mjs --model=nanbeige --streams=2
```
