# KV codec quality

Teacher-forced comparison of each KV codec against 16-bit on the same text:
`run.sh <kv-codec> <name>` writes next-token logits for every scored token of
`template.json` (4 chat replies + 2 long-context retrievals) with Magnitude's
evaluation harness; `kl.py <name>` scores KL(16-bit ‖ codec) and top-1
agreement against `out-dense`. `needle_agree.py` checks hidden-code retrieval
and greedy-reply prefix agreement through a running server.

Needs: `cargo build --release -p magnitude-harness` in `magnitude-inference`,
an `artifacts.json` (`{"model", "target", "target_sha256", "drafter": null}`),
and numpy (`kl.py`). Magnitude's Metal cache (~/Library/Caches/seismic) grows
~200 MB per codec; clear it between runs on a tight disk.

## Results: LFM2.5-24B-A2B Q3_K_XL, Apple M-series GPU, 2026-12-08

449 scored tokens, weight cap 4 GB, context 8192. A repeat 16-bit run gives
KL 0 exactly (deterministic), so every difference is the codec.

| KV        | KL mean | KL p99 | top-1 = 16-bit | hidden codes (5) | reply prefix agreement |
|-----------|---------|--------|----------------|------------------|------------------------|
| 16-bit    | 0       | 0      | 100%           | 5/5              | 100%                   |
| 8/8       | 0.0013  | 0.023  | 98.9%          | 5/5              | 57%                    |
| 8/4       | 0.0091  | 0.086  | 97.2%          | 5/5              | 11%                    |
| 4/4       | 0.0167  | 0.25   | 95.8%          | 5/5              | 13%                    |
| 8/2       | 0.081   | 1.12   | 91.8%          | 5/5              | 12%                    |
| 4/2       | 0.110   | 1.25   | 91.0%          | 5/5              | 5%                     |

2-bit values cost most on the long-context retrieval answer (KL ≈ 0.6–0.7 on
that lane) though the code was still found.
