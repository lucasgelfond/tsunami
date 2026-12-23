// Generic Rotary Position Embedding (RoPE) supporting NEOX and Interleaved layouts,
// partial RoPE (`rot_pairs`), and per-token positions for continuous batching.

struct Params {
    batch_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    rot_pairs: u32,
    is_neox: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<u32>;
@group(0) @binding(2) var<storage, read_write> qk: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dim = params.head_dim >> 1u;
    let rot_pairs = select(half_dim, params.rot_pairs, params.rot_pairs > 0u && params.rot_pairs <= half_dim);
    let total_pairs = params.batch_tokens * params.num_heads * rot_pairs;
    let idx = gid.x;
    if (idx >= total_pairs) {
        return;
    }

    let pair = idx % rot_pairs;
    let tmp = idx / rot_pairs;
    let head = tmp % params.num_heads;
    let tok = tmp / params.num_heads;

    let pos = f32(positions[tok]);
    let freq = 1.0 / pow(params.rope_theta, f32(pair * 2u) / f32(rot_pairs * 2u));
    let angle = pos * freq;
    let c = cos(angle);
    let s = sin(angle);

    let base = (tok * params.num_heads + head) * params.head_dim;
    let i0 = select(pair * 2u, pair, params.is_neox != 0u);
    let i1 = select(pair * 2u + 1u, pair + half_dim, params.is_neox != 0u);
    let x0 = qk[base + i0];
    let x1 = qk[base + i1];
    qk[base + i0] = x0 * c - x1 * s;
    qk[base + i1] = x0 * s + x1 * c;
}
