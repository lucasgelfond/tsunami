"""Turns a DFlash2 drafter (.safetensors) into a Core ML model for the Neural Engine: the graph of web/src/executors/webnn/drafter.ts.

    .venv/bin/python convert.py <drafter.safetensors> <target.gguf> <out.mlpackage> [--context 512] [--bits 8|16]

The target gives its output head: the model answers with each slot's score for every token. `context` is the target's captured layers after `fc`, which the
engine's GPU works out already.
"""
import argparse

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from gguf import GGUFReader
from gguf.quants import dequantize

from dflash2 import Draft

F16 = np.float16
TINY = F16(6.2e-5)
PART = 16000
# The running sum passes a half's largest number (241,470 against 65,504), so it is kept at 1/16. No smaller: the target's embeddings are near 0.01,
# and what falls under 6e-5 is lost.
SUM = F16(1 / 16)
# The caller gives embeddings times this: the Neural Engine is not exact on numbers as small as they are.
GIVEN = 64
EPS = 1e-5


def head(path):
    tensors = {t.name: t for t in GGUFReader(path).tensors}
    t = tensors.get("output.weight") or tensors["token_embd.weight"]
    return dequantize(t.data, t.tensor_type).astype(F16)


def build(d, vocabulary, S):
    H, B, D, HD = d.hidden, d.block, d.head, d.head // 2
    L, N, KV = d.layers, d.heads, d.kv_heads
    G, C, K = d.groups, d.hidden // d.groups, d.kernel
    share = N // KV
    f16 = lambda name: d.read(name).astype(F16)
    spec = lambda *shape: mb.TensorSpec(shape=shape, dtype=types.fp16)

    def conv(x, *names):
        weight = np.concatenate([f16(n) for n in names])
        return mb.conv(x=x, weight=weight[:, :, None, None], pad_type="valid")

    def rms(x, name, axis, shape, scale=1):
        # Brought to 8 at most first: no square overflows a half, and the mean stays well above its smallest number even where one value is
        # forty times the others. `scale` is what `x` is kept at.
        eighth = mb.mul(x=mb.add(x=mb.reduce_max(x=mb.abs(x=x), axes=[axis], keep_dims=True), y=F16(8 * TINY)), y=F16(1 / 8))
        x = mb.real_div(x=x, y=eighth)
        eps = mb.real_div(x=F16(EPS**0.5 * scale), y=eighth)
        mean = mb.add(x=mb.reduce_mean(x=mb.mul(x=x, y=x), axes=[axis], keep_dims=True), y=mb.mul(x=eps, y=eps))
        return mb.mul(x=mb.mul(x=x, y=mb.pow(x=mb.add(x=mean, y=TINY), y=F16(-0.5))), y=f16(name).reshape(shape))

    def heads(x, count, width):
        return mb.transpose(x=mb.reshape(x=x, shape=[1, count, D, width]), perm=[0, 1, 3, 2])

    def turn(x, count, cos, sin):
        a, b = mb.split(x=mb.reshape(x=x, shape=[count, B, HD, 2]), num_splits=2, axis=3)
        cos, sin = (mb.reshape(x=t, shape=[1, B, HD, 1]) for t in (cos, sin))
        r0 = mb.sub(x=mb.mul(x=a, y=cos), y=mb.mul(x=b, y=sin))
        r1 = mb.add(x=mb.mul(x=b, y=cos), y=mb.mul(x=a, y=sin))
        return mb.reshape(x=mb.concat(values=[r0, r1], axis=3), shape=[1, count, B, D])

    def moving(x, name):
        base = f16(f"{name}.base_kernel")
        parts = mb.split(x=conv(x, f"{name}.kernel_projection.weight"), num_splits=2 * K, axis=1)

        def kernel(half, o):
            part = mb.tile(x=mb.reshape(x=parts[half * K + o], shape=[1, G, 1, B]), reps=[1, 1, C, 1])
            return mb.add(x=mb.reshape(x=part, shape=[1, H, 1, B]), y=base[half, o].reshape(1, H, 1, 1))

        def run(half, y):
            total = mb.mul(x=kernel(half, 0), y=y)
            for o in range(1, K):
                late = mb.concat(values=[np.zeros((1, H, 1, o), F16), mb.slice_by_size(x=y, begin=[0, 0, 0, 0], size=[1, H, 1, B - o])], axis=3)
                total = mb.add(x=total, y=mb.mul(x=kernel(half, o), y=late))
            return total

        return run

    @mb.program(
        input_specs=[spec(1, H, 1, B), spec(1, 1, B, HD), spec(1, 1, B, HD), spec(1, H, 1, B), spec(1, 1, B, HD), spec(1, 1, B, HD),
                     spec(1, 1, B, S + B), spec(L, KV, D, S), spec(L, KV, S, D)],
        opset_version=ct.target.iOS18,
    )
    def program(context, cos_taps, sin_taps, x, cos, sin, mask, k_in, v_in):
        context = rms(context, "hidden_norm.weight", 1, (1, H, 1, 1))
        new_k, new_v = [], []
        for i in range(L):
            p = f"layers.{i}.self_attn."
            k, v = mb.split(x=conv(context, p + "k_proj.weight", p + "v_proj.weight"), num_splits=2, axis=1)
            k = turn(rms(heads(k, KV, B), p + "k_layernorm.weight", 3, (1, 1, 1, D)), KV, cos_taps, sin_taps)
            new_k.append(mb.transpose(x=k, perm=[0, 1, 3, 2]))
            new_v.append(heads(v, KV, B))
        k_out = mb.concat(values=[mb.slice_by_size(x=k_in, begin=[0, 0, 0, B], size=[L, KV, D, S - B]), mb.concat(values=new_k, axis=0)], axis=3, name="k_out")
        v_out = mb.concat(values=[mb.slice_by_size(x=v_in, begin=[0, 0, B, 0], size=[L, KV, S - B, D]), mb.concat(values=new_v, axis=0)], axis=2, name="v_out")
        ks, vs = mb.split(x=k_out, num_splits=L, axis=0), mb.split(x=v_out, num_splits=L, axis=0)

        h = mb.mul(x=x, y=F16(SUM / GIVEN))
        for i in range(L):
            p = f"layers.{i}."
            a = p + "self_attn."
            n = rms(h if i else x, p + "input_layernorm.weight", 1, (1, H, 1, 1), SUM if i else GIVEN)
            kernel = moving(n, p + "attention_conv")
            qkv = conv(kernel(0, n), a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight")
            q, k, v = mb.split(x=qkv, split_sizes=[N * D, KV * D, KV * D], axis=1)
            q = turn(rms(heads(q, N, B), a + "q_layernorm.weight", 3, (1, 1, 1, D)), N, cos, sin)
            k = turn(rms(heads(k, KV, B), a + "k_layernorm.weight", 3, (1, 1, 1, D)), KV, cos, sin)
            k = mb.concat(values=[ks[i], mb.transpose(x=k, perm=[0, 1, 3, 2])], axis=3)
            v = mb.concat(values=[vs[i], heads(v, KV, B)], axis=2)
            q = mb.reshape(x=q, shape=[1, KV, share * B, D])
            score = mb.mul(x=mb.matmul(x=q, y=k), y=F16(D**-0.5))
            score = mb.add(x=mb.reshape(x=score, shape=[KV, share, B, S + B]), y=mask)
            score = mb.reshape(x=mb.softmax(x=score, axis=3), shape=[1, KV, share * B, S + B])
            out = mb.reshape(x=mb.matmul(x=score, y=v), shape=[1, N, B, D])
            out = mb.reshape(x=mb.transpose(x=out, perm=[0, 1, 3, 2]), shape=[1, N * D, 1, B])
            h = mb.add(x=h, y=kernel(1, conv(mb.mul(x=out, y=SUM), a + "out_proj.weight")))

            n = rms(h, p + "post_attention_layernorm.weight", 1, (1, H, 1, 1), SUM)
            kernel = moving(n, p + "mlp_conv")
            gate, up = mb.split(x=conv(kernel(0, n), p + "mlp.w1.weight", p + "mlp.w3.weight"), num_splits=2, axis=1)
            h = mb.add(x=h, y=kernel(1, conv(mb.mul(x=mb.mul(x=mb.silu(x=gate), y=SUM), y=up), p + "mlp.w2.weight")))

        h = mb.slice_by_size(x=rms(h, "norm.weight", 1, (1, H, 1, 1), SUM), begin=[0, 0, 0, 1], size=[1, H, 1, B - 1])
        selector = conv(h, "candidate_selector.hidden_projection.weight")
        rows = lambda t, width, name: mb.transpose(x=mb.reshape(x=t, shape=[width, B - 1]), perm=[1, 0], name=name)
        # The Neural Engine takes at most 16,384 channels at once, so the head goes in parts. Picking the best is left to the caller: a topk here
        # moves work to the CPU and takes three times as long.
        logits = [rows(mb.conv(x=h, weight=vocabulary[a : a + PART][:, :, None, None], pad_type="valid"), len(vocabulary[a : a + PART]), f"logits_{n}")
                  for n, a in enumerate(range(0, len(vocabulary), PART))]
        return *logits, rows(selector, d.rank, "selector"), k_out, v_out

    return program


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("draft")
    args.add_argument("target")
    args.add_argument("out")
    args.add_argument("--context", type=int, default=512)
    args.add_argument("--bits", type=int, default=8, choices=(8, 16))
    args = args.parse_args()
    model = ct.convert(build(Draft(args.draft), head(args.target), args.context), minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                       compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
    if args.bits == 8:
        model = cto.linear_quantize_weights(model, cto.OptimizationConfig(cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=65536)))
    model.save(args.out)
