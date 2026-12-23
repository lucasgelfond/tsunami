# Tsunami Architecture & Magnitude Interop Guide

Tsunami provides **execution providers** for hardware targets that native CUDA/Metal/Vulkan runtimes do not cover:

- **WebGPU** (browser & WGPU compute kernels — TypeScript in `src/executors/webgpu/`, Rust in `crates/tsunami-webgpu`)
- **WebNN** (browser Core ML / Apple Neural Engine — TypeScript in `src/executors/webnn/`)
- **Core ML ANE** (App Store-safe native Apple Neural Engine — `crates/tsunami-coreml`, `crates/tsunami-ane`)
- **ANE-Native** (macOS-only private `AppleNeuralEngine.framework` MIL emitter — `crates/tsunami-ane-native`, intentionally isolated from `tsunami-coreml` so private symbols never leak into App Store builds)

Tsunami is designed to work **either standalone** (zero native dependencies, running directly from TypeScript in `src/`) **or plugged into Magnitude** with minimal upstream changes.

---

## Mental Model: Two Loosely Coupled Layers

Think of Magnitude and Tsunami as communicating purely across **data contracts and narrow execution traits**—never through shared runtime internals:

```
┌──────────────────────────────────────────────────────────────────────┐
│                         MAGNITUDE (Upstream)                         │
│  Artifacts (GGUF/HF) · Tokenizer & Chat · Family Contracts · Planner │
│  Scheduler · Metal/CUDA/Vulkan Target Execution · Generation Loop    │
└───────────────────┬───────────────────────────────┬──────────────────┘
                    │ Seam 1 (Native Speculation)   │ Seam 2 (Direct Backend)
                    │ `ExternalDrafter` trait       │ `seismic` Toolchain /
                    │ (tokens + optional features)  │ DirectDevice traits
┌───────────────────▼───────────────────────────────▼──────────────────┐
│                         TSUNAMI (Providers)                          │
│  Native Rust:  tsunami-ane · tsunami-coreml · tsunami-ane-native     │
│                tsunami-webgpu · seismic-compat · tsunami-magnitude   │
│  Browser TS:   src/ (WebGPU + WebNN + self-contained core)           │
└──────────────────────────────────────────────────────────────────────┘
```

### 1. Native Coupling: Keep Upstream Magnitude Changes Tiny
When pairing Tsunami's native ANE / Core ML / WebGPU providers with Magnitude (or a Magnitude fork):

- **All Tsunami provider code lives in Tsunami**, not inside Magnitude.
- **Seam 1 — Speculative Drafting (`ExternalDrafter`)**:
  - Magnitude's `magnitude-generation` loop exposes a narrow `ExternalDrafter` / `ExternalDraftSession` seam (`prime`, `propose`, `observe`, `fork`, `evict`) with `MethodRequirements { head: false }`.
  - Tsunami's [`crates/tsunami-magnitude`](file:///Users/lucasgelfond/Projects/tsunami/crates/tsunami-magnitude/src/lib.rs) implements that trait over `tsunami-ane` / `tsunami-coreml` / `tsunami-ane-native`.
  - Result: Magnitude keeps 100% of GPU VRAM, KV caches, MoE expert banks, and tokenization/sampling; Tsunami only runs draft proposals on separate silicon (ANE) and consumes optional target residual taps (`FeatureRows`).
- **Seam 2 — Direct Execution Backends (`seismic-compat`)**:
  - [`crates/seismic-compat`](file:///Users/lucasgelfond/Projects/tsunami/crates/seismic-compat/src/lib.rs) mirrors Seismic's `ProgramSource`, `Toolchain`, `Artifact`, and `DirectDevice` traits for **WebGPU**, **WebNN**, and **ANE**.
  - When upstreaming into Magnitude's `seismic/backends/{webgpu,webnn,ane}`, only the trait glue moves—kernel emitters and provider runtimes stay unchanged.

### 2. Browser Usage: Self-Contained TypeScript (`src/`)
In the browser, Magnitude's native Rust crates (`magnitude-artifacts`, `magnitude-chat`) don't yet compile to `wasm32-unknown-unknown` because they pull in OS file I/O (`seismic-io`), OS threads (`seismic-threads`), and C Oniguruma (`tokenizers/onig`).

Therefore Tsunami ships a **self-contained TypeScript package** directly in `src/` (no separate `build/` step needed—Node 22 and `web/serve.mjs` execute `src/**/*.ts` natively via type stripping, and bundlers like Vite/esbuild/Bun import `src/` directly):
- **Core (`src/core/`)**: Range-chunked GGUF v2/v3 + safetensors loader, universal quant repackers, Progressive Bit-Plane L2-certified readout, GGUF-embedded byte-BPE / SentencePiece tokenizer, and lossless speculative runner.
- **Contracts (`src/families/`)**: Pure data contracts (`DecoderContract`, `DraftDefinition`) mirroring `magnitude-family-contracts`, with zero backend logic.
- **Providers (`src/executors/{webgpu,webnn}/`)**: Generic executors that interpret any valid `DecoderContract` / `DraftDefinition` with zero per-model hardcoding.
- **Runtime (`src/runtime.ts`)**: `createTsunamiRuntime(...)` works standalone from a GGUF URL, **or** accepts externally supplied `decoderContract`, `draftDefinition`, and `tokenizer` (so a Magnitude server or future WASM bridge can drive Tsunami's WebGPU/WebNN providers without using Tsunami's GGUF parser or tokenizer).

### 3. Developer Guidelines
- **Never put model-family `if (arch === ...)` branches in executors.** Model quirks belong in `families/registry.ts` (emitting pure data contracts); executors only read contract fields.
- **Keep Core ML (`tsunami-coreml`) and private ANE (`tsunami-ane-native`) in separate crates.** Never merge them behind Cargo features.
- **No Magnitude TS target is required inside Magnitude.** If a TypeScript app wants browser inference, it simply imports `@tsunami/web` (or `@tsunami/web/runtime`) directly from `src/`.
- **Typecheck & Test:**
  ```bash
  npm run typecheck          # strict tsc check (noEmit + erasableSyntaxOnly)
  npm test                   # runs all TS unit/contract/shader/parity tests directly on src/
  cargo test --workspace     # runs all Rust provider, stress & live Core ML ANE parity tests
  npm run verify:kernels     # Chrome Canary live WebGPU + WebNN ANE kernel micro-tests & MoE/WebNN E2E
  npm run verify:models      # Chrome Canary WebGPU end-to-end verification (3 model families)
  npm run verify:spec        # Chrome Canary WebGPU + WebNN ANE speculative verification
  ```
