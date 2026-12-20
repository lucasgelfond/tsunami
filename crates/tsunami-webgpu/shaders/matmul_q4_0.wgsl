// Dense quantized WgpuQ4_0 matmul: `out[tok, row] = dot(x[tok, :], W_wgpu_q4[row, :])`
//
// Reads Tsunami's 4-byte-aligned split `WgpuQ4_0` format (repacked from GGML Q4_0 on OPFS ingest):
//   - `[0 .. total_blocks * 4)` u32 words: 4 u32 words per 32-element block (zero byte-shifting!)
//   - `[total_blocks * 4 ..)` u32 words:   packed f16 scales (2 scales per u32 via `unpack2x16float`)

struct Params {
    batch_tokens: u32,
    in_dim: u32,
    out_dim: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_q4: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let tok = gid.y;
    if (row >= params.out_dim || tok >= params.batch_tokens) {
        return;
    }

    let blocks_per_row = params.in_dim / 32u;
    let total_blocks = params.out_dim * blocks_per_row;
    let scales_word_base = total_blocks * 4u;
    let row_blk_base = row * blocks_per_row;
    let x_base = tok * params.in_dim;

    var acc: f32 = 0.0;
    for (var b = 0u; b < blocks_per_row; b += 1u) {
        let blk_idx = row_blk_base + b;
        let q_word = blk_idx * 4u;
        let scale_pair = unpack2x16float(w_q4[scales_word_base + (blk_idx >> 1u)]);
        let scale = select(scale_pair.x, scale_pair.y, (blk_idx & 1u) != 0u);
        let xo = x_base + b * 32u;

        var s: f32 = 0.0;
        for (var w = 0u; w < 4u; w += 1u) {
            let packed = w_q4[q_word + w];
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

    out[tok * params.out_dim + row] = acc;
}
