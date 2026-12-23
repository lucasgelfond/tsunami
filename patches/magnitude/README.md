# Vendored Magnitude Patches (Pending Upstream PRs)

Tsunami pairs directly with [Magnitude](https://github.com/magnitudedev/magnitude) via minimal, surgical seams rather than forking the full engine. While our upstream PRs are waiting for maintainer review, we vendor the exact patch series here so anyone can build and run **Nanbeige 4.3 3B** and **Apple Neural Engine (`ExternalDrafter`)** support today.

> **Upstream status:** We would love to upstream all of these cleanly into `magnitudedev/magnitude` and drop this patch directory once merged.

## Patch Series

| Patch | Upstream PR | Summary |
|---|---|---|
| [`0001-nanbeige-sentencepiece-tokenizer-pr646.patch`](./0001-nanbeige-sentencepiece-tokenizer-pr646.patch) | [magnitudedev/magnitude#646](https://github.com/magnitudedev/magnitude/pull/646) | SentencePiece BPE tokenizer (`llama` / `default` profile, score-derived merges, `MetaspacePrefixed` normalization) for Nanbeige 4.3 GGUFs. |
| [`0002-nanbeige-family-architecture-pr647.patch`](./0002-nanbeige-family-architecture-pr647.patch) | [magnitudedev/magnitude#647](https://github.com/magnitudedev/magnitude/pull/647) | Recognizes `nanbeige` looped-Llama architecture (`num_loops = 2`, 22 physical blocks unrolled to 44 layers). |
| [`0003-external-drafter-ane-pr814.patch`](./0003-external-drafter-ane-pr814.patch) | [magnitudedev/magnitude#814](https://github.com/magnitudedev/magnitude/pull/814) | Adds `ExternalDrafter` / `ExternalDraftSession` / `ExternalDraftMethod` seam in `magnitude-generation` so Core ML / ANE / WebNN drafters plug directly into Magnitude's speculative verifier and scheduler without touching Metal/Vulkan executors. |
| [`0004-wasm32-family-contracts.patch`](./0004-wasm32-family-contracts.patch) | *(pending)* | Adds `cfg(not(any(unix, windows)))` fallback stubs in `seismic-io` so `magnitude-artifacts`, `magnitude-family-contracts`, `magnitude-family-registry`, and `magnitude-family-dflash` compile cleanly to `wasm32-unknown-unknown`. |
| [`0005-wasm32-chat-tokenizer.patch`](./0005-wasm32-chat-tokenizer.patch) | *(pending)* | Gates native-only C++ template/grammar/generation deps behind default feature `full` in `magnitude-chat` and uses `tokenizers` pure-Rust `fancy-regex` on `wasm32`, allowing `ByteBpeTokenizer` + `gguf_byte_bpe` to run directly in browser WASM. |
| [`0006-ios-metal-target.patch`](./0006-ios-metal-target.patch) | *(pending)* | Enables `aarch64-apple-ios` Metal (`target_vendor = "apple"`, `MTLCreateSystemDefaultDevice()`, OS-version Metal4 guards, macOS-gated IOKit/system_profiler, `os_proc_available_memory()` jetsam budget, CUDA/Vulkan strip, batched `useResources`, iOS 4-run decode chunk cap, Apple QoS split, in-process Prepare thread, GPU/timeline telemetry, and background `cut_off()` + token continuation). |
| [`0007-kv-affine-codecs.patch`](./0007-kv-affine-codecs.patch) | *(pending)* | Bit-parametric Metal affine KV cache codecs (`K8/K4/K2 × V8/V4/V2`) derived from static code-plane extents. |
| [`0008-moe-ssd-foresight.patch`](./0008-moe-ssd-foresight.patch) | *(pending)* | Cross-layer MoE expert SSD prefetch (`Prefetch::foresee`) using the ledger's online co-activation predictor. |

## Usage

```bash
chmod +x patches/magnitude/apply.sh
./patches/magnitude/apply.sh
cargo test --manifest-path crates/tsunami-magnitude/Cargo.toml
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer IPHONEOS_DEPLOYMENT_TARGET=18.0 \
  cargo check --manifest-path crates/tsunami-ios/Cargo.toml --target aarch64-apple-ios
```

This creates a local patched checkout at `vendor/magnitude/` (gitignored) and builds `tsunami-magnitude` against it with zero manual fork juggling.
