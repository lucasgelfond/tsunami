// Paged Grouped-Query Attention (GQA) supporting dynamic head_dim (up to 512),
// continuous batching, causal masking, and native `exp2` online softmax.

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

const LOG2E: f32 = 1.4426950408889634;

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> token_seq_id: array<u32>;
@group(0) @binding(5) var<storage, read> token_pos: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;
@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;

var<workgroup> sh_dot: array<f32, 32>;

// 1 workgroup of 32 threads per (head, tok), up to 4 vec4s per lane (supports head_dim <= 512!)
@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wid.x;
    let tok = wid.y;
    if (head >= params.num_heads || tok >= params.batch_tokens) {
        return;
    }

    let kv_head = (head * params.num_kv_heads) / params.num_heads;
    let seq = token_seq_id[tok];
    let pos = token_pos[tok];
    let d_v4 = params.head_dim >> 2u;
    let chunks = (d_v4 + 31u) >> 5u;
    let q_base = (tok * params.num_heads + head) * d_v4;
    let q_mult = params.scale * LOG2E;

    var qv: array<vec4<f32>, 4>;
    var acc: array<vec4<f32>, 4>;
    for (var c: u32 = 0u; c < 4u; c += 1u) {
        let idx = lid.x + c * 32u;
        qv[c] = select(vec4<f32>(0.0), q[q_base + min(idx, d_v4 - 1u)] * q_mult, idx < d_v4);
        acc[c] = vec4<f32>(0.0);
    }

    let kv_stride_tok = params.num_kv_heads * d_v4;
    let kv_stride_blk = params.kv_block_size * kv_stride_tok;

    var m: f32 = -1e30;
    var l: f32 = 0.0;

    for (var t = 0u; t <= pos; t += 1u) {
        let blk_idx = t / params.kv_block_size;
        let blk_off = t % params.kv_block_size;
        let phys_blk = page_table[seq * params.max_blocks_per_seq + blk_idx];
        let kv_base = phys_blk * kv_stride_blk + blk_off * kv_stride_tok + kv_head * d_v4;

        var partial: f32 = 0.0;
        for (var c: u32 = 0u; c < chunks; c += 1u) {
            let idx = lid.x + c * 32u;
            if (idx < d_v4) {
                partial += dot(qv[c], k_cache[kv_base + idx]);
            }
        }
        sh_dot[lid.x] = partial;
        workgroupBarrier();
        for (var s: u32 = 16u; s > 0u; s >>= 1u) {
            if (lid.x < s) { sh_dot[lid.x] += sh_dot[lid.x + s]; }
            workgroupBarrier();
        }
        let score = sh_dot[0];

        let m_new = max(m, score);
        let alpha = exp2(m - m_new);
        let p = exp2(score - m_new);
        l = l * alpha + p;
        for (var c: u32 = 0u; c < chunks; c += 1u) {
            let idx = lid.x + c * 32u;
            let vv = select(vec4<f32>(0.0), v_cache[kv_base + min(idx, d_v4 - 1u)], idx < d_v4);
            acc[c] = fma(vv, vec4<f32>(p), acc[c] * alpha);
        }
        m = m_new;
    }

    let inv_l = 1.0 / max(l, 1e-12);
    for (var c: u32 = 0u; c < chunks; c += 1u) {
        let idx = lid.x + c * 32u;
        if (idx < d_v4) {
            out[q_base + idx] = acc[c] * inv_l;
        }
    }
}
