// Slot-mapped MoE WgpuQ4_0 fused SwiGLU (gate + up) and down-projection compute kernels.
//
// Reads experts directly from Tsunami's paged VRAM slot pool via `slot_table[expert_id]`.
// Each slot holds one contiguous 4 KiB-aligned `.tsu` expert bundle `(gate, up, down)`
// repacked into 4-byte-aligned split `WgpuQ4_0` (pure u32 aligned loads, zero byte-shift overhead).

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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> expert_ids: array<u32>;
@group(0) @binding(3) var<storage, read> expert_weights: array<f32>;
@group(0) @binding(4) var<storage, read> slot_table: array<u32>;
@group(0) @binding(5) var<storage, read> expert_pool: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

fn dot_wgpu_q4_row(
    mat_word_base: u32,
    total_rows: u32,
    row: u32,
    x_base: u32,
    in_dim: u32,
) -> f32 {
    let blocks_per_row = in_dim / 32u;
    let total_blocks = total_rows * blocks_per_row;
    let scales_word_base = mat_word_base + total_blocks * 4u;
    let row_blk_base = row * blocks_per_row;

    var acc: f32 = 0.0;
    for (var b = 0u; b < blocks_per_row; b += 1u) {
        let blk_idx = row_blk_base + b;
        let q_word = mat_word_base + blk_idx * 4u;
        let scale_pair = unpack2x16float(expert_pool[scales_word_base + (blk_idx >> 1u)]);
        let scale = select(scale_pair.x, scale_pair.y, (blk_idx & 1u) != 0u);
        let xo = x_base + b * 32u;

        var s: f32 = 0.0;
        for (var w = 0u; w < 4u; w += 1u) {
            let packed = expert_pool[q_word + w];
            let base_j = w * 4u;
            for (var k = 0u; k < 4u; k += 1u) {
                let byte = (packed >> (k * 8u)) & 0xFFu;
                let q0 = f32(i32(byte & 0x0Fu) - 8);
                let q1 = f32(i32((byte >> 4u) & 0x0Fu) - 8);
                let j = base_j + k;
                s += q0 * x[xo + j] + q1 * x[xo + j + 16u];
            }
        }
        acc += s * scale;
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
    let x_base = tok * params.in_dim;

    let g = dot_wgpu_q4_row(slot_base + params.gate_word_off, params.out_dim, row, x_base, params.in_dim);
    let u = dot_wgpu_q4_row(slot_base + params.up_word_off, params.out_dim, row, x_base, params.in_dim);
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
        let h_base = pair * params.in_dim;
        sum += w * dot_wgpu_q4_row(down_base, params.out_dim, row, h_base, params.in_dim);
    }
    out[tok * params.out_dim + row] = sum;
}
