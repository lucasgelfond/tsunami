// Dense quantized WgpuQ4_0 matmul: `out[tok, row] = dot(x[tok, :], W_wgpu_q4[row, :])`
//
// Vectorized vec4 loads + subgroup-free portable workgroup reduction over Split-SOA `WgpuQ4_0`.

struct Params {
    batch_tokens: u32,
    in_dim: u32,
    out_dim: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_q4: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let tok = gid.y;
    if (row >= params.out_dim || tok >= params.batch_tokens) {
        return;
    }

    let blocks_per_row = params.in_dim >> 5u;
    let total_blocks = params.out_dim * blocks_per_row;
    let scales_word_base = total_blocks * 4u;
    let row_blk_base = row * blocks_per_row;
    let x_base_v4 = tok * (params.in_dim >> 2u);

    var acc: f32 = 0.0;
    for (var b = 0u; b < blocks_per_row; b += 1u) {
        let blk_idx = row_blk_base + b;
        let q_word = blk_idx * 4u;
        let scale_pair = unpack2x16float(w_q4[scales_word_base + (blk_idx >> 1u)]);
        let scale = select(scale_pair.x, scale_pair.y, (blk_idx & 1u) != 0u);
        let xo = x_base_v4 + (b << 3u);

        let x0 = x[xo + 0u]; let x1 = x[xo + 1u]; let x2 = x[xo + 2u]; let x3 = x[xo + 3u];
        let x4 = x[xo + 4u]; let x5 = x[xo + 5u]; let x6 = x[xo + 6u]; let x7 = x[xo + 7u];
        let sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        let sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        let p0 = w_q4[q_word + 0u]; let p1 = w_q4[q_word + 1u];
        let p2 = w_q4[q_word + 2u]; let p3 = w_q4[q_word + 3u];
        let s = dot(lo4_f32(p0), x0) + dot(lo4_f32(p1), x1) + dot(lo4_f32(p2), x2) + dot(lo4_f32(p3), x3)
              + dot(hi4_f32(p0), x4) + dot(hi4_f32(p1), x5) + dot(hi4_f32(p2), x6) + dot(hi4_f32(p3), x7);
        acc = fma(s - 8.0 * sum_x, scale, acc);
    }

    out[tok * params.out_dim + row] = acc;
}
