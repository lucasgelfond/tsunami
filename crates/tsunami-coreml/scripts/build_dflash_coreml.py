#!/usr/bin/env python3
"""
Pure-Python Core ML (.mlmodel -> .mlmodelc) generator for DFlash-style ANE drafters.
Requires ZERO PyTorch / coremltools / numpy — only Python 3 stdlib + Xcode's `coremlcompiler`.

Builds an FP16 multi-layer SwiGLU residual neural network targeting Apple Neural Engine
(`MLComputeUnitsCPUAndNeuralEngine`) with inputs:
  - `input_ids`:       [context_len] Float16 (token IDs / embeddings)
  - `target_features`: [feature_dim] Float16 (optional fused target hidden-state taps for DFlash2)
and output:
  - `draft_tokens`:    [draft_k, vocab_head] Float16 (or [draft_k] token indices / scores)
"""

import argparse
import math
import os
import random
import shutil
import struct
import subprocess
import sys


# ---- Minimal Protobuf wire encoder (zero external dependencies) ----

def varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def tag(field: int, wire: int) -> bytes:
    return varint((field << 3) | wire)


def f_varint(field: int, val: int) -> bytes:
    return tag(field, 0) + varint(val)


def f_bytes(field: int, data: bytes) -> bytes:
    return tag(field, 2) + varint(len(data)) + data


def f_str(field: int, s: str) -> bytes:
    return f_bytes(field, s.encode("utf-8"))


def f_float(field: int, val: float) -> bytes:
    return tag(field, 5) + struct.pack("<f", val)


def float32_to_fp16_bytes(values) -> bytes:
    return struct.pack(f"<{len(values)}e", *values)


# Core ML ArrayFeatureType.ArrayDataType enum values
DT_FLOAT16 = 65552
DT_FLOAT32 = 65568
DT_INT32 = 131104


def make_feature_desc(name: str, shape: list[int], data_type: int) -> bytes:
    # ArrayFeatureType: field 1 = repeated int64 shape, field 2 = ArrayDataType dataType
    arr = b"".join(f_varint(1, d) for d in shape) + f_varint(2, data_type)
    # FeatureType: field 5 = multiArrayType
    ftype = f_bytes(5, arr)
    # FeatureDescription: field 1 = name, field 3 = type
    return f_str(1, name) + f_bytes(3, ftype)


def make_weight_fp16(count: int, scale: float, rng: random.Random) -> bytes:
    vals = [(rng.random() - 0.5) * 2.0 * scale for _ in range(count)]
    # WeightParams: field 2 = bytes float16Value
    return f_bytes(2, float32_to_fp16_bytes(vals))


def make_layer(name: str, inputs: list[str], outputs: list[str], param_field: int, param_body: bytes) -> bytes:
    msg = f_str(1, name)
    for inp in inputs:
        msg += f_str(2, inp)
    for out in outputs:
        msg += f_str(3, out)
    msg += f_bytes(param_field, param_body)
    return msg


def inner_product_layer(name: str, inp: str, out: str, in_ch: int, out_ch: int, rng: random.Random) -> bytes:
    scale = 1.0 / math.sqrt(max(in_ch, 1))
    w = make_weight_fp16(in_ch * out_ch, scale, rng)
    # InnerProductLayerParams (field 140):
    #   1: inputChannels, 2: outputChannels, 10: hasBias, 20: weights
    body = f_varint(1, in_ch) + f_varint(2, out_ch) + f_varint(10, 0) + f_bytes(20, w)
    return make_layer(name, [inp], [out], 140, body)


def sigmoid_layer(name: str, inp: str, out: str) -> bytes:
    # NeuralNetworkLayer.activation = 130; ActivationParams.sigmoid = 40
    body = f_bytes(40, b"")
    return make_layer(name, [inp], [out], 130, body)


def add_layer(name: str, a: str, b: str, out: str) -> bytes:
    # NeuralNetworkLayer.add = 230
    return make_layer(name, [a, b], [out], 230, b"")


def mul_layer(name: str, a: str, b: str, out: str) -> bytes:
    # NeuralNetworkLayer.multiply = 231
    return make_layer(name, [a, b], [out], 231, b"")


def build_dflash_mlmodel(
    context_len: int,
    hidden: int,
    inter: int,
    num_layers: int,
    draft_k: int,
    vocab_head: int,
    with_target_features: bool,
    feature_dim: int,
    seed: int = 2026,
) -> bytes:
    rng = random.Random(seed)
    layers = []

    # Project input_ids [context_len] -> hidden [hidden]
    layers.append(inner_product_layer("tok_embed_proj", "input_ids", "h_tok", context_len, hidden, rng))

    if with_target_features:
        # DFlash2 target hidden-state fusion: project target_features [feature_dim] -> [hidden] and add!
        layers.append(inner_product_layer("feat_fuse_proj", "target_features", "h_feat", feature_dim, hidden, rng))
        layers.append(add_layer("dflash_fuse_add", "h_tok", "h_feat", "h_0"))
    else:
        # Identity residual via zero-cost pass-through naming
        layers[-1] = inner_product_layer("tok_embed_proj", "input_ids", "h_0", context_len, hidden, rng)

    # Stacked SwiGLU residual blocks (exact DFlash2 MLP compute profile on Apple Neural Engine!)
    for i in range(num_layers):
        prev = f"h_{i}"
        nxt = f"h_{i + 1}"
        layers.append(inner_product_layer(f"blk{i}_gate", prev, f"g_{i}", hidden, inter, rng))
        layers.append(sigmoid_layer(f"blk{i}_sig", f"g_{i}", f"s_{i}"))
        layers.append(mul_layer(f"blk{i}_silu", f"g_{i}", f"s_{i}", f"silu_{i}"))
        layers.append(inner_product_layer(f"blk{i}_up", prev, f"u_{i}", hidden, inter, rng))
        layers.append(mul_layer(f"blk{i}_glu", f"silu_{i}", f"u_{i}", f"glu_{i}"))
        layers.append(inner_product_layer(f"blk{i}_down", f"glu_{i}", f"d_{i}", inter, hidden, rng))
        layers.append(add_layer(f"blk{i}_res", prev, f"d_{i}", nxt))

    # Parallel block-K draft head: [hidden] -> [draft_k * vocab_head]
    out_dim = draft_k * vocab_head
    layers.append(inner_product_layer("draft_head", f"h_{num_layers}", "draft_tokens", hidden, out_dim, rng))

    # NeuralNetwork (field 500): field 1 = repeated NeuralNetworkLayer,
    # field 5 = arrayInputShapeMapping (1 = EXACT_ARRAY_MAPPING)
    nn_body = b"".join(f_bytes(1, l) for l in layers) + f_varint(5, 1)

    # ModelDescription (field 2): field 1 = input, field 10 = output
    inputs = [make_feature_desc("input_ids", [context_len], DT_FLOAT16)]
    if with_target_features:
        inputs.append(make_feature_desc("target_features", [feature_dim], DT_FLOAT16))
    outputs = [make_feature_desc("draft_tokens", [out_dim], DT_FLOAT16)]

    desc = b"".join(f_bytes(1, inp) for inp in inputs) + b"".join(f_bytes(10, out) for out in outputs)

    # Model: field 1 = specificationVersion (7 = iOS 16 / macOS 13 FP16 ANE), field 2 = description, field 500 = neuralNetwork
    return f_varint(1, 7) + f_bytes(2, desc) + f_bytes(500, nn_body)


def main():
    ap = argparse.ArgumentParser(description="Build & compile a DFlash-shaped FP16 Core ML ANE drafter (.mlmodelc)")
    ap.add_argument("--name", default="Qwen4-35B-A3B-DFlash2", help="Output base name (without .mlmodelc)")
    ap.add_argument("--out-dir", required=True, help="Directory to write <name>.mlmodelc into")
    ap.add_argument("--context-len", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--inter", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--vocab-head", type=int, default=16)
    ap.add_argument("--with-target-features", action="store_true")
    ap.add_argument("--feature-dim", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mlmodel_path = os.path.join(args.out_dir, f"{args.name}.mlmodel")
    mlmodelc_path = os.path.join(args.out_dir, f"{args.name}.mlmodelc")
    if os.path.exists(mlmodelc_path):
        shutil.rmtree(mlmodelc_path)

    raw = build_dflash_mlmodel(
        context_len=args.context_len,
        hidden=args.hidden,
        inter=args.inter,
        num_layers=args.layers,
        draft_k=args.draft_k,
        vocab_head=args.vocab_head,
        with_target_features=args.with_target_features,
        feature_dim=args.feature_dim,
    )
    with open(mlmodel_path, "wb") as f:
        f.write(raw)

    env = os.environ.copy()
    env.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    cmd = ["xcrun", "coremlcompiler", "compile", mlmodel_path, args.out_dir]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, res.stderr, file=sys.stderr)
        sys.exit(res.returncode)

    os.remove(mlmodel_path)
    print(f"Compiled FP16 ANE DFlash drafter -> {mlmodelc_path} ({len(raw) / 1048576:.2f} MiB raw spec)")


if __name__ == "__main__":
    main()
