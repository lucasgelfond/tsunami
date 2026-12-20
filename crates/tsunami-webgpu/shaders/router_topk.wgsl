// MoE Router: computes `logits = x @ W_router^T`, softmax, and top-k selection per token.

struct RouterParams {
    batch_tokens: u32,
    hidden_dim: u32,
    num_experts: u32,
    top_k: u32,
    norm_topk_prob: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> params: RouterParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_router: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_weights: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tok = gid.x;
    if (tok >= params.batch_tokens) {
        return;
    }
    let x_base = tok * params.hidden_dim;
    let n_exp = params.num_experts;

    // Max logit for numerically stable softmax (supports up to 256 experts in local array).
    var logits: array<f32, 256>;
    var max_v: f32 = -1e30;
    for (var e = 0u; e < n_exp; e += 1u) {
        let w_base = e * params.hidden_dim;
        var acc: f32 = 0.0;
        for (var d = 0u; d < params.hidden_dim; d += 1u) {
            acc += x[x_base + d] * w_router[w_base + d];
        }
        logits[e] = acc;
        if (acc > max_v) {
            max_v = acc;
        }
    }

    var exp_sum: f32 = 0.0;
    for (var e = 0u; e < n_exp; e += 1u) {
        logits[e] = exp(logits[e] - max_v);
        exp_sum += logits[e];
    }
    for (var e = 0u; e < n_exp; e += 1u) {
        logits[e] /= exp_sum;
    }

    // Greedy top-k selection (k <= 16).
    var top_sum: f32 = 0.0;
    let out_base = tok * params.top_k;
    for (var k = 0u; k < params.top_k; k += 1u) {
        var best_e: u32 = 0u;
        var best_p: f32 = -1.0;
        for (var e = 0u; e < n_exp; e += 1u) {
            if (logits[e] > best_p) {
                best_p = logits[e];
                best_e = e;
            }
        }
        out_ids[out_base + k] = best_e;
        out_weights[out_base + k] = best_p;
        top_sum += best_p;
        logits[best_e] = -2.0;
    }

    if (params.norm_topk_prob != 0u && top_sum > 0.0) {
        for (var k = 0u; k < params.top_k; k += 1u) {
            out_weights[out_base + k] /= top_sum;
        }
    }
}
