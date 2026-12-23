// Slot-mapped MoE WgpuQ4_0 fused SwiGLU (gate + up) and down-projection compute kernels.
//
// Reads experts directly from Tsunami's paged VRAM slot pool via `slot_table[expert_id]`.
// Vectorized `vec4<f32>` loads + `sum_x` factoring eliminate per-weight `-8` subtractions.

struct MoeParams {
    batch_tokens: u32,
    top_k: u32,
    in_dim: u32,
    out_dim: u32,
    slot_stride_words: u32,
    gate_word_off: u32,
    up_word_off: u32,
    down_word_off: u32,
}

@group(0) @binding(0) var<uniform> params: MoeParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> expert_ids: array<u32>;
@group(0) @binding(3) var<storage, read> expert_weights: array<f32>;
@group(0) @binding(4) var<storage, read> slot_table: array<u32>;
@group(0) @binding(5) var<storage, read> expert_pool: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

fn lo4_f32(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(w & 0xFu),
        f32((w >> 8u) & 0xFu),
        f32((w >> 16u) & 0xFu),
        f32((w >> 24u) & 0xFu),
    );
}

fn hi4_f32(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((w >> 4u) & 0xFu),
        f32((w >> 12u) & 0xFu),
        f32((w >> 20u) & 0xFu),
        f32((w >> 28u) & 0xFu),
    );
}

fn dot_wgpu_q4_row(
    mat_word_base: u32,
    total_rows: u32,
    row: u32,
    x_base_v4: u32,
    in_dim: u32,
) -> f32 {
    let blocks_per_row = in_dim >> 5u;
    let total_blocks = total_rows * blocks_per_row;
    let scales_word_base = mat_word_base + total_blocks * 4u;
    let row_blk_base = row * blocks_per_row;

    var acc: f32 = 0.0;
    for (var b = 0u; b < blocks_per_row; b += 1u) {
        let blk_idx = row_blk_base + b;
        let q_word = mat_word_base + blk_idx * 4u;
        let scale_pair = unpack2x16float(expert_pool[scales_word_base + (blk_idx >> 1u)]);
        let scale = select(scale_pair.x, scale_pair.y, (blk_idx & 1u) != 0u);
        let xo = x_base_v4 + (b << 3u);

        let x0 = x[xo + 0u]; let x1 = x[xo + 1u]; let x2 = x[xo + 2u]; let x3 = x[xo + 3u];
        let x4 = x[xo + 4u]; let x5 = x[xo + 5u]; let x6 = x[xo + 6u]; let x7 = x[xo + 7u];
        let sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        let sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        let p0 = expert_pool[q_word + 0u]; let p1 = expert_pool[q_word + 1u];
        let p2 = expert_pool[q_word + 2u]; let p3 = expert_pool[q_word + 3u];
        let s = dot(lo4_f32(p0), x0) + dot(lo4_f32(p1), x1) + dot(lo4_f32(p2), x2) + dot(lo4_f32(p3), x3)
              + dot(hi4_f32(p0), x4) + dot(hi4_f32(p1), x5) + dot(hi4_f32(p2), x6) + dot(hi4_f32(p3), x7);
        acc = fma(s - 8.0 * sum_x, scale, acc);
    }
    return acc;
}

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

// Pass 1: Fused `silu(gate(x)) * up(x)` per `(token, k)` routed slot.
@compute @workgroup_size(64)
fn moe_gate_up_swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let pair = gid.y;
    let total_pairs = params.batch_tokens * params.top_k;
    if (row >= params.out_dim || pair >= total_pairs) {
        return;
    }

    let tok = pair / params.top_k;
    let eid = expert_ids[pair];
    let slot = slot_table[eid];
    let slot_base = slot * params.slot_stride_words;
    let x_base_v4 = tok * (params.in_dim >> 2u);

    let g = dot_wgpu_q4_row(slot_base + params.gate_word_off, params.out_dim, row, x_base_v4, params.in_dim);
    let u = dot_wgpu_q4_row(slot_base + params.up_word_off, params.out_dim, row, x_base_v4, params.in_dim);
    out[pair * params.out_dim + row] = silu(g) * u;
}

// Pass 2: Weighted sum over top-k experts' down projections into `[batch_tokens, hidden_dim]`.
@compute @workgroup_size(64)
fn moe_down_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let tok = gid.y;
    if (row >= params.out_dim || tok >= params.batch_tokens) {
        return;
    }

    var sum: f32 = 0.0;
    for (var k = 0u; k < params.top_k; k += 1u) {
        let pair = tok * params.top_k + k;
        let eid = expert_ids[pair];
        let w = expert_weights[pair];
        let slot = slot_table[eid];
        let down_base = slot * params.slot_stride_words + params.down_word_off;
        let h_base_v4 = pair * (params.in_dim >> 2u);
        sum = fma(w, dot_wgpu_q4_row(down_base, params.out_dim, row, h_base_v4, params.in_dim), sum);
    }
    out[tok * params.out_dim + row] = sum;
}
