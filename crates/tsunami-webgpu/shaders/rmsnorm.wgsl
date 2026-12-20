// RMSNorm over `hidden_dim` for batched tokens `[batch_tokens, hidden_dim]`.

struct Params {
    batch_tokens: u32,
    hidden_dim: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> shared_sq: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tok = wg_id.x;
    if (tok >= params.batch_tokens) {
        return;
    }
    let dim = params.hidden_dim;
    let base = tok * dim;

    var acc: f32 = 0.0;
    var i = lid.x;
    while (i < dim) {
        let v = x[base + i];
        acc += v * v;
        i += 256u;
    }
    shared_sq[lid.x] = acc;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            shared_sq[lid.x] += shared_sq[lid.x + stride];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(shared_sq[0] / f32(dim) + params.eps);

    i = lid.x;
    while (i < dim) {
        out[base + i] = x[base + i] * inv_rms * weight[i];
        i += 256u;
    }
}
