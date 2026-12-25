# Tsunami Architecture & Magnitude Interop Guide

Tsunami provides **alternate execution backends and target infrastructure** on top of [Magnitude](https://github.com/magnitudedev/magnitude) for hardware targets that desktop CUDA/Metal/Vulkan runtimes do not cover:

- **WebGPU** (browser & WGPU quantized compute kernels — TypeScript in [`src/executors/webgpu/`](./src/executors/webgpu/), Rust in [`crates/tsunami-webgpu/`](./crates/tsunami-webgpu/))
- **WebNN** (browser Core ML / Apple Neural Engine speculative drafting — TypeScript in [`src/executors/webnn/`](./src/executors/webnn/))
- **Apple Neural Engine (Core ML & MIL)** (native macOS + iOS — [`crates/tsunami-ane/`](./crates/tsunami-ane/), App Store-safe public Core ML by default on macOS & iOS; optional macOS-only `ane-native` MIL dispatch strictly gated off on iOS)
- **iOS (`aarch64-apple-ios`)** (backend-only staticlib/rlib combining Magnitude iOS Metal + Core ML ANE + jetsam/watchdog telemetry — [`crates/tsunami-ios/`](./crates/tsunami-ios/))

---

## Mental Model: Two Loosely Coupled Layers

Magnitude owns **model semantics, GGUF/HF artifacts, family contracts, tokenizers, planning, and native Metal/CUDA/Vulkan target execution**. Tsunami owns **alternate execution providers and target compilation glue**, communicating with Magnitude across narrow contracts and traits:

```
┌──────────────────────────────────────────────────────────────────────┐
│                   MAGNITUDE (Pinned @ 3ba3f7b + patches/)            │
│  Artifacts (GGUF/HF) · Tokenizer & Chat · Family Contracts · Planner │
│  Scheduler · Metal/CUDA/Vulkan Target Execution · Generation Loop    │
└───────────┬──────────────────────────┬────────────────────┬──────────┘
            │ Seam 1 (Native ANE)      │ Seam 2 (Browser)   │ Seam 3 (Direct)
            │ `ExternalDrafter` trait  │ `tsunami-magnitude │ `seismic-compat`
            │ (tokens + FeatureRows)   │  -wasm` (WASM)     │ traits
┌───────────▼──────────────────────────▼────────────────────▼──────────┐
│                         TSUNAMI (Backends)                           │
│  Native Rust:  tsunami-ane · tsunami-ios · tsunami-magnitude         │
│                tsunami-webgpu · seismic-compat · tsunami-{core,...}  │
│  Browser TS:   src/ (WebGPU target + WebNN ANE / WebGPU DFlash2)     │
└──────────────────────────────────────────────────────────────────────┘
```

### 1. Native Coupling: Minimal Upstream Patches
All upstream-pending Magnitude changes live as atomic patches in [`patches/magnitude/`](./patches/magnitude/README.md) (`0001`–`0008`), applied cleanly to `vendor/magnitude/` by `./patches/magnitude/apply.sh`:

- **Seam 1 — Speculative Drafting (`ExternalDrafter`, PR #814):**
  - `magnitude-generation` exposes a narrow `ExternalDrafter` / `ExternalDraftSession` seam (`prime`, `propose`, `observe`, `fork`, `evict`) with `MethodRequirements { head: false }`.
  - [`crates/tsunami-magnitude`](./crates/tsunami-magnitude/src/lib.rs) implements that trait over [`crates/tsunami-ane`](./crates/tsunami-ane/src/lib.rs).
  - Magnitude keeps 100% of GPU VRAM, KV caches, MoE expert banks, and tokenization/sampling; Tsunami runs speculative draft proposals on the Apple Neural Engine and consumes optional target residual taps (`FeatureRows`).
- **Seam 2 — iOS Backend (`crates/tsunami-ios`):**
  - Patches `0006`–`0008` enable Magnitude's Metal engine on `aarch64-apple-ios` (jetsam `os_proc_available_memory()`, CUDA/Vulkan strip, Apple QoS split, GPU/timeline telemetry, background `cut_off()`/continuation, parametric affine KV codecs `K8/K4/K2 × V8/V4/V2`, and cross-layer MoE SSD foresight).
  - [`crates/tsunami-ios`](./crates/tsunami-ios/src/lib.rs) packages Magnitude iOS Metal + `tsunami-ane` (App Store-safe Core ML only) + safe `telemetry` wrappers as a pure backend library with no UI or HTTP server.
- **Seam 3 — Direct Execution Backends (`seismic-compat`):**
  - [`crates/seismic-compat`](./crates/seismic-compat/src/lib.rs) mirrors Seismic's `ProgramSource`, `Toolchain`, `Artifact`, and `DirectDevice` traits for **WebGPU**, **WebNN**, and **ANE** (depending on `tsunami-ane` with `default-features = false` to stay 100% pure Rust).

### 2. Browser Architecture: Magnitude WASM Front-End + TypeScript Backends (`src/`)
Rather than duplicating Magnitude's model-family recognizers and tokenizers in TypeScript, [`crates/tsunami-magnitude-wasm`](./crates/tsunami-magnitude-wasm/) compiles Magnitude's real `magnitude-family-registry`, `magnitude-family-dflash`, `magnitude-chat` (`ByteBpeTokenizer`), and `minijinja` Jinja chat templates to `wasm32-unknown-unknown` (patches `0004`–`0005`):

- **WASM Bridge (`src/core/magnitude-wasm.ts`)**: Calls Magnitude's compiled WASM registry and tokenizer directly from browser or Node.js.
- **Core (`src/core/`)**: Range-chunked GGUF v2/v3 + safetensors loader (supports >2 GiB models via HTTP Range requests), universal quant repackers, Progressive Bit-Plane L2-certified readout, and lossless single- and dual-stream speculative runners.
- **Contracts (`src/families/`)**: Data contracts (`DecoderContract`, `DraftDefinition`) hydrated directly from Magnitude WASM.
- **Providers (`src/executors/{webgpu,webnn}/`)**: Generic executors that interpret any valid `DecoderContract` / `DraftDefinition` with zero per-model hardcoding.
- **Runtime (`src/runtime.ts`)**: `createTsunamiRuntime(...)` orchestrates loading, WASM recognition/tokenization, WebGPU target decode/verify, and WebNN ANE or WebGPU speculative drafting.

### 3. Developer Guidelines
- **Never put model-family `if (arch === ...)` branches in executors.** Model architecture quirks belong in Magnitude's family recognizers; executors only read contract fields.
- **Keep `ane-native` strictly macOS-only and opt-in.** Default builds of `tsunami-ane` and `tsunami-ios` link only public `CoreML.framework` and `Foundation.framework` so iOS App Store builds never reference private Apple frameworks.
- **Typecheck & Test:**
  ```bash
  ./patches/magnitude/apply.sh   # populate vendor/magnitude at pinned commit + patches 0001-0008
  npm run build:wasm             # compile Magnitude family registry + tokenizer to web/pkg/
  npm run typecheck              # strict tsc check (noEmit + erasableSyntaxOnly)
  npm test                       # Node + WASM unit, shader, tokenizer & parity tests
  cargo test --workspace         # Rust provider, cache/scheduler stress & live Core ML ANE parity
  cargo test --manifest-path crates/tsunami-magnitude/Cargo.toml
  ```
