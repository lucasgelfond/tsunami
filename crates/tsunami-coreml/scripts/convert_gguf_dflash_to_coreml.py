#!/usr/bin/env python3
"""
Pure-Python GGUF (DFlash / DFlash2 / DSpark) -> Core ML FP16 (.mlmodelc) exporter for Apple Neural Engine.
Zero PyTorch / coremltools / numpy required — only Python 3 stdlib + Xcode `coremlcompiler`.

Reads a real DFlash GGUF file (F32 / F16 / BF16 tensors), extracts:
  - `fc.weight` (target-feature fusion projection, if present)
  - `blk.{i}.ffn_gate.weight`, `blk.{i}.ffn_up.weight`, `blk.{i}.ffn_down.weight`
and packs them into an FP16 Core ML NeuralNetwork compiled via `xcrun coremlcompiler`
targeting `MLComputeUnitsCPUAndNeuralEngine` (100% App Store safe on iOS & macOS).
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys

from build_dflash_coreml import (
    DT_FLOAT16,
    add_layer,
    f_bytes,
    f_str,
    f_varint,
    make_feature_desc,
    make_layer,
    mul_layer,
    sigmoid_layer,
)

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

# GGUF metadata value type sizes/readers
def read_u32(f): return struct.unpack("<I", f.read(4))[0]
def read_u64(f): return struct.unpack("<Q", f.read(8))[0]
def read_str(f):
    n = read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def skip_gguf_val(f, vtype):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        f.seek(fixed[vtype], os.SEEK_CUR)
    elif vtype == 8:
        _ = read_str(f)
    elif vtype == 9:
        elem_type = read_u32(f)
        count = read_u64(f)
        if elem_type in fixed:
            f.seek(fixed[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                skip_gguf_val(f, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_header(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        version = read_u32(f)
        n_tensors = read_u64(f)
        n_kv = read_u64(f)
        meta = {}
        for _ in range(n_kv):
            key = read_str(f)
            vtype = read_u32(f)
            if vtype == 8:
                meta[key] = read_str(f)
            elif vtype == 4:
                meta[key] = read_u32(f)
            elif vtype == 10:
                meta[key] = read_u64(f)
            else:
                skip_gguf_val(f, vtype)
        tensors = {}
        for _ in range(n_tensors):
            name = read_str(f)
            n_dims = read_u32(f)
            dims = [read_u64(f) for _ in range(n_dims)]
            ttype = read_u32(f)
            offset = read_u64(f)
            tensors[name] = (dims, ttype, offset)
        alignment = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
        return version, meta, tensors, data_offset


def read_tensor_as_fp16_bytes(f, data_offset: int, dims: list[int], ttype: int, offset: int) -> bytes:
    count = 1
    for d in dims:
        count *= d
    f.seek(data_offset + offset)
    if ttype == GGML_TYPE_F16:
        return f.read(count * 2)
    elif ttype == GGML_TYPE_F32:
        vals = struct.unpack(f"<{count}f", f.read(count * 4))
        return struct.pack(f"<{count}e", *[max(-65504.0, min(65504.0, v)) for v in vals])
    elif ttype == GGML_TYPE_BF16:
        raw = f.read(count * 2)
        u16s = struct.unpack(f"<{count}H", raw)
        # Convert BF16 -> F32 -> FP16 clamped
        out = bytearray(count * 2)
        for i, h in enumerate(u16s):
            val = struct.unpack("<f", struct.pack("<I", h << 16))[0]
            if val > 65504.0:
                val = 65504.0
            elif val < -65504.0:
                val = -65504.0
            struct.pack_into("<e", out, i * 2, val)
        return bytes(out)
    else:
        raise ValueError(f"Unsupported GGUF tensor type {ttype} (expected F16/BF16/F32)")


def ip_from_fp16(name: str, inp: str, out: str, in_ch: int, out_ch: int, fp16_bytes: bytes) -> bytes:
    w = f_bytes(2, fp16_bytes)
    body = f_varint(1, in_ch) + f_varint(2, out_ch) + f_varint(10, 0) + f_bytes(20, w)
    return make_layer(name, [inp], [out], 140, body)


def main():
    ap = argparse.ArgumentParser(description="Convert real DFlash2 GGUF SwiGLU blocks to Core ML FP16 .mlmodelc")
    ap.add_argument("gguf", help="Path to DFlash2/DSpark .gguf file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-layers", type=int, default=8)
    args = ap.parse_args()

    version, meta, tensors, data_offset = parse_gguf_header(args.gguf)
    arch = meta.get("general.architecture", "unknown")
    print(f"GGUF v{version}: arch={arch}, tensors={len(tensors)}, data_offset={data_offset}")

    block_ids = sorted(
        {
            int(k.split(".")[1])
            for k in tensors
            if k.startswith("blk.") and k.endswith(".ffn_gate.weight")
        }
    )[: args.max_layers]
    if not block_ids:
        print("No blk.N.ffn_gate.weight tensors found in GGUF.", file=sys.stderr)
        sys.exit(1)

    first_dims = tensors[f"blk.{block_ids[0]}.ffn_gate.weight"][0]
    hidden, inter = int(first_dims[0]), int(first_dims[1])
    print(f"Exporting {len(block_ids)} SwiGLU blocks (hidden={hidden}, inter={inter}) -> FP16 ANE Core ML")

    layers = []
    with open(args.gguf, "rb") as f:
        if "fc.weight" in tensors:
            fc_dims, fc_type, fc_off = tensors["fc.weight"]
            feat_in, feat_out = int(fc_dims[0]), int(fc_dims[1])
            fc_bytes = read_tensor_as_fp16_bytes(f, data_offset, fc_dims, fc_type, fc_off)
            layers.append(ip_from_fp16("fc_fuse", "target_features", "h_0", feat_in, feat_out, fc_bytes))
            has_fc = True
            feat_dim = feat_in
        else:
            has_fc = False
            feat_dim = hidden

        for idx, blk in enumerate(block_ids):
            prev = f"h_{idx}" if (has_fc or idx > 0) else "target_features"
            nxt = f"h_{idx + 1}" if idx + 1 < len(block_ids) else "draft_tokens"
            for role, inp_name, out_name, in_c, out_c in [
                ("ffn_gate", prev, f"g_{idx}", hidden, inter),
                ("ffn_up", prev, f"u_{idx}", hidden, inter),
            ]:
                dims, ttype, off = tensors[f"blk.{blk}.{role}.weight"]
                w_bytes = read_tensor_as_fp16_bytes(f, data_offset, dims, ttype, off)
                layers.append(ip_from_fp16(f"blk{blk}_{role}", inp_name, out_name, in_c, out_c, w_bytes))
            layers.append(sigmoid_layer(f"blk{blk}_sig", f"g_{idx}", f"s_{idx}"))
            layers.append(mul_layer(f"blk{blk}_silu", f"g_{idx}", f"s_{idx}", f"silu_{idx}"))
            layers.append(mul_layer(f"blk{blk}_glu", f"silu_{idx}", f"u_{idx}", f"glu_{idx}"))
            dims, ttype, off = tensors[f"blk.{blk}.ffn_down.weight"]
            w_down = read_tensor_as_fp16_bytes(f, data_offset, dims, ttype, off)
            layers.append(ip_from_fp16(f"blk{blk}_down", f"glu_{idx}", f"d_{idx}", inter, hidden, w_down))
            layers.append(add_layer(f"blk{blk}_res", prev, f"d_{idx}", nxt))

    nn_body = b"".join(f_bytes(1, l) for l in layers) + f_varint(5, 1)
    desc = (
        f_bytes(1, make_feature_desc("target_features", [feat_dim], DT_FLOAT16))
        + f_bytes(10, make_feature_desc("draft_tokens", [hidden], DT_FLOAT16))
    )
    raw = f_varint(1, 7) + f_bytes(2, desc) + f_bytes(500, nn_body)

    out_name = args.name or os.path.splitext(os.path.basename(args.gguf))[0].replace("-BF16", "")
    os.makedirs(args.out_dir, exist_ok=True)
    mlmodel_path = os.path.join(args.out_dir, f"{out_name}.mlmodel")
    mlmodelc_path = os.path.join(args.out_dir, f"{out_name}.mlmodelc")
    if os.path.exists(mlmodelc_path):
        shutil.rmtree(mlmodelc_path)
    with open(mlmodel_path, "wb") as f:
        f.write(raw)

    env = os.environ.copy()
    env.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    subprocess.run(["xcrun", "coremlcompiler", "compile", mlmodel_path, args.out_dir], env=env, check=True)
    os.remove(mlmodel_path)
    print(f"Exported real GGUF DFlash2 weights -> {mlmodelc_path}")


if __name__ == "__main__":
    main()
