# Tsunami

A lightweight, Seismic-free **Rust + WebGPU + OPFS** inference engine for running **sparse MoE, dense, hybrid, and looped (recurrent-depth) transformers** directly in the browser.

## Architecture

- **`crates/tsunami-core`** — Architecture-neutral model specs (`Dense`, `MoE`, `Shared+Routed MoE`, `Looped` / recurrent-depth schedules), quantization block geometry, and `ComputeBackend` trait.
- **`crates/tsunami-gguf`** — Streaming GGUF v2/v3 header parser + layer-by-layer repacker into Tsunami's **4 KiB-aligned, expert-bundled `.tsu` layout** (1 contiguous OPFS read per expert miss, 1x disk footprint).
- **`crates/tsunami-cache`** — 3-tier expert residency manager (**WebGPU VRAM slots → Worker RAM ring → OPFS**) with pinning, frequency-aware eviction (S3-FIFO/LFU-LRU), and lookahead prefetching.
- **`crates/tsunami-scheduler`** — Continuous batching scheduler (for concurrent browser-tab agents + MTP/speculative draft verification), paged KV cache, and content-hashed OPFS prefix cache.
- **`crates/tsunami-webgpu`** — Hand-written WGSL compute kernels (including slot-mapped quantized MoE SwiGLU matmul) and `wasm-bindgen` bindings.
- **`web/`** — Browser harness: dedicated OPFS `FileSystemSyncAccessHandle` worker, double-buffered WebGPU `MAP_WRITE` staging ring, hardware profiler, and interactive streaming benchmark.

## Quick start

```bash
# Run all native unit & end-to-end tests
cargo test --workspace

# Check wasm32 build
cargo check -p tsunami-webgpu --target wasm32-unknown-unknown

# Build wasm package into web/pkg
wasm-pack build crates/tsunami-webgpu --target web --out-dir ../../web/pkg

# Serve web/ with COOP/COEP headers for SharedArrayBuffer + OPFS
node web/serve.mjs
```
