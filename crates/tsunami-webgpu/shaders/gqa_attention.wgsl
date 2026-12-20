// Paged Grouped-Query Attention (GQA) supporting continuous batching & causal masking.

struct AttnParams {
    batch_tokens: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_block_size: u32,
    max_blocks_per_seq: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: AttnParams;
// Query `[batch_tokens, num_heads, head_dim]`
@group(0) @binding(1) var<storage, read> q: array<f32>;
// Paged K/V pools: `[num_kv_blocks, kv_block_size, num_kv_heads, head_dim]`
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
// Per-token sequence index & causal position
@group(0) @binding(4) var<storage, read> token_seq_id: array<u32>;
@group(0) @binding(5) var<storage, read> token_pos: array<u32>;
// Page table: `[num_seqs, max_blocks_per_seq]` -> `kv_block_id`
@group(0) @binding(6) var<storage, read> page_table: array<u32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let head = gid.x;
    let tok = gid.y;
    if (head >= params.num_heads || tok >= params.batch_tokens) {
        return;
    }

    let kv_head = (head * params.num_kv_heads) / params.num_heads;
    let seq = token_seq_id[tok];
    let pos = token_pos[tok];
    let d = params.head_dim;
    let q_base = (tok * params.num_heads + head) * d;

    // Online softmax (FlashAttention-style single pass over causal history `0..=pos`).
    var m: f32 = -1e30;
    var l: f32 = 0.0;
    var acc: array<f32, 128>;
    for (var i = 0u; i < d; i += 1u) {
        acc[i] = 0.0;
    }

    let kv_stride_tok = params.num_kv_heads * d;
    let kv_stride_blk = params.kv_block_size * kv_stride_tok;

    for (var t = 0u; t <= pos; t += 1u) {
        let blk_idx = t / params.kv_block_size;
        let blk_off = t % params.kv_block_size;
        let phys_blk = page_table[seq * params.max_blocks_per_seq + blk_idx];
        let kv_base = phys_blk * kv_stride_blk + blk_off * kv_stride_tok + kv_head * d;

        var score: f32 = 0.0;
        for (var i = 0u; i < d; i += 1u) {
            score += q[q_base + i] * k_cache[kv_base + i];
        }
        score *= params.scale;

        let m_new = max(m, score);
        let alpha = exp(m - m_new);
        let p = exp(score - m_new);
        l = l * alpha + p;
        for (var i = 0u; i < d; i += 1u) {
            acc[i] = acc[i] * alpha + p * v_cache[kv_base + i];
        }
        m = m_new;
    }

    let out_base = (tok * params.num_heads + head) * d;
    for (var i = 0u; i < d; i += 1u) {
        out[out_base + i] = acc[i] / max(l, 1e-12);
    }
}
