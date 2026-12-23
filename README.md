<p align="center">
  <img alt="TSUNAMI" src="assets/hero-banner.svg" width="340">
</p>

<p align="center">
  A lightweight <strong>TypeScript + Rust · WebGPU + WebNN / ANE + OPFS</strong> inference engine for running dense, hybrid, sparse MoE, and looped transformers with speculative decoding in the browser and natively on Apple Silicon.
</p>

## Architecture

- **`crates/tsunami-core`** — Architecture-neutral model specs (`Dense`, `MoE`, `Shared+Routed MoE`, `Looped` / recurrent-depth schedules), quantization block geometry, and `ComputeBackend` trait.
- **`crates/tsunami-gguf`** — Streaming GGUF v2/v3 header parser + layer-by-layer repacker into Tsunami's **4 KiB-aligned, expert-bundled `.tsu` layout** (1 contiguous OPFS read per expert miss, 1x disk footprint).
- **`crates/tsunami-cache`** — 3-tier expert residency manager (**WebGPU VRAM slots → Worker RAM ring → OPFS**) with pinning, frequency-aware eviction (S3-FIFO/LFU-LRU), and lookahead prefetching.
- **`crates/tsunami-scheduler`** — Continuous batching scheduler (for concurrent browser-tab agents + MTP/speculative draft verification), paged KV cache, and content-hashed OPFS prefix cache.
- **`crates/tsunami-webgpu`** — Hand-written WGSL compute kernels (including slot-mapped quantized MoE SwiGLU matmul) and `wasm-bindgen` bindings.
- **`web/`** — Browser harness: dedicated OPFS `FileSystemSyncAccessHandle` worker, double-buffered WebGPU `MAP_WRITE` staging ring, hardware profiler, and interactive streaming benchmark.

## Magnitude Integration & Vendored Patches

Tsunami integrates with [Magnitude](https://github.com/magnitudedev/magnitude) through minimal, surgical seams rather than forking the engine (`crates/tsunami-magnitude`). While our upstream PRs are pending review, we vendor the exact patch series in [`patches/magnitude/`](./patches/magnitude/README.md) — we would love to upstream all of these cleanly:

- **PR #646** (`0001-nanbeige-sentencepiece-tokenizer-pr646.patch`): SentencePiece BPE tokenizer for Nanbeige 4.3
- **PR #647** (`0002-nanbeige-family-architecture-pr647.patch`): Nanbeige looped-Llama architecture recognition
- **PR #814** (`0003-external-drafter-ane-pr814.patch`): `ExternalDrafter` seam for Core ML / ANE / WebNN drafters
- **`0004-wasm32-family-contracts.patch`**: `seismic-io` non-unix/windows stubs so all 12+ Magnitude model families + DFlash compile to `wasm32-unknown-unknown`
- **`0005-wasm32-chat-tokenizer.patch`**: Feature-gate native-only C++ templates/grammar in `magnitude-chat` and switch `tokenizers` to pure-Rust `fancy-regex` on `wasm32`

```bash
# Populate vendor/magnitude with all 5 patches applied
./patches/magnitude/apply.sh

# Build Magnitude's real family registry + tokenizer + Jinja templates to browser WASM
npm run build:wasm

# Test the native Magnitude + Tsunami ANE bridge crate
cargo test --manifest-path crates/tsunami-magnitude/Cargo.toml
```

## Quick start

```bash
# TypeScript typecheck & unit tests (WebGPU + WebNN browser runtime in src/)
npm run typecheck
npm test

# Run all native Rust unit & Core ML ANE parity tests
cargo test --workspace

# Serve web/ + demo/ with COOP/COEP headers
node web/serve.mjs

# Record a sequential 3-way comparison video with Playwright + ffmpeg
npm run bench:video                                                # LFM 3 1.7B (1-stream)
node web/bench-video.mjs --model=lfm3 --streams=2 --prompts=4      # LFM 3 1.7B (2-stream)
node web/bench-video.mjs --model=nanbeige --streams=2              # Nanbeige 4.3 3B (2-stream)
```
