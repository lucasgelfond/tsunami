# Vendored Magnitude Patches (Pending Upstream PRs)

Tsunami pairs directly with [Magnitude](https://github.com/magnitudedev/magnitude) via minimal, surgical seams rather than forking the full engine. While our upstream PRs are waiting for maintainer review, we vendor the exact patch series here so anyone can build and run **Nanbeige 4.3 3B** and **Apple Neural Engine (`ExternalDrafter`)** support today.

> **Upstream status:** We would love to upstream all of these cleanly into `magnitudedev/magnitude` and drop this patch directory once merged.

## Patch Series

| Patch | Upstream PR | Summary |
|---|---|---|
| [`0001-nanbeige-sentencepiece-tokenizer-pr646.patch`](./0001-nanbeige-sentencepiece-tokenizer-pr646.patch) | [magnitudedev/magnitude#646](https://github.com/magnitudedev/magnitude/pull/646) | SentencePiece BPE tokenizer (`llama` / `default` profile, score-derived merges, `MetaspacePrefixed` normalization) for Nanbeige 4.3 GGUFs. |
| [`0002-nanbeige-family-architecture-pr647.patch`](./0002-nanbeige-family-architecture-pr647.patch) | [magnitudedev/magnitude#647](https://github.com/magnitudedev/magnitude/pull/647) | Recognizes `nanbeige` looped-Llama architecture (`num_loops = 2`, 22 physical blocks unrolled to 44 layers). |
| [`0003-external-drafter-ane-pr814.patch`](./0003-external-drafter-ane-pr814.patch) | [magnitudedev/magnitude#814](https://github.com/magnitudedev/magnitude/pull/814) | Adds `ExternalDrafter` / `ExternalDraftSession` / `ExternalDraftMethod` seam in `magnitude-generation` so Core ML / ANE / WebNN drafters plug directly into Magnitude's speculative verifier and scheduler without touching Metal/Vulkan executors. |

## Usage

```bash
chmod +x patches/magnitude/apply.sh
./patches/magnitude/apply.sh
cargo test --manifest-path crates/tsunami-magnitude/Cargo.toml
```

This creates a local patched checkout at `vendor/magnitude/` (gitignored) and builds `tsunami-magnitude` against it with zero manual fork juggling.
