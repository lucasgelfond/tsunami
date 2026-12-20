// Rotary Position Embedding (RoPE) supporting per-token positions for continuous batching.

struct Params {
    batch_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    rope_theta: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<u32>;
@group(0) @binding(2) var<storage, read_write> qk: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dim = params.head_dim / 2u;
    let total_pairs = params.batch_tokens * params.num_heads * half_dim;
    let idx = gid.x;
    if (idx >= total_pairs) {
        return;
    }

    let pair = idx % half_dim;
    let tmp = idx / half_dim;
    let head = tmp % params.num_heads;
    let tok = tmp / params.num_heads;

    let pos = f32(positions[tok]);
    let freq = 1.0 / pow(params.rope_theta, f32(pair * 2u) / f32(params.head_dim));
    let angle = pos * freq;
    let c = cos(angle);
    let s = sin(angle);

    let base = (tok * params.num_heads + head) * params.head_dim;
    let x0 = qk[base + pair];
    let x1 = qk[base + pair + half_dim];
    qk[base + pair] = x0 * c - x1 * s;
    qk[base + pair + half_dim] = x0 * s + x1 * c;
}
