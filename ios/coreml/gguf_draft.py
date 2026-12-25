"""Writes an LFM 3 DFlash2 drafter (.safetensors) as the .gguf the engine reads, laid out as LiquidAI's own, which it does not take.

    .venv/bin/python gguf_draft.py <drafter.safetensors> <target.gguf> <out.gguf>
"""
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter

from dflash2 import Draft

NAMES = {
    "fc.weight": "fc.weight", "hidden_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight", "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
LAYER = {
    "attention_conv.base_kernel": "attn_conv_base", "attention_conv.kernel_projection.weight": "attn_conv_proj.weight", "input_layernorm.weight": "attn_norm.weight",
    "mlp.w1.weight": "ffn_gate.weight", "mlp.w2.weight": "ffn_down.weight", "mlp.w3.weight": "ffn_up.weight", "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.k_layernorm.weight": "attn_k_norm.weight", "self_attn.k_proj.weight": "attn_k.weight", "self_attn.out_proj.weight": "attn_output.weight",
    "self_attn.q_layernorm.weight": "attn_q_norm.weight", "self_attn.q_proj.weight": "attn_q.weight", "self_attn.v_proj.weight": "attn_v.weight",
}


def halves(x, width):
    """Each head's pairs side by side become its first and second halves: how the engine turns positions."""
    return x.reshape(-1, width // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


def tensor(d, name):
    x = d.read(name)
    return halves(x, d.head) if any(s in name for s in ("q_proj", "k_proj", "q_layernorm", "k_layernorm")) else x


if __name__ == "__main__":
    d = Draft(sys.argv[1])
    out = GGUFWriter(sys.argv[3], "dflash")
    put = lambda key, value: out.add_uint32(f"dflash.{key}", value)
    for key, value in {"block_count": d.layers, "context_length": 128000, "embedding_length": d.hidden, "feed_forward_length": d.inter, "attention.head_count": d.heads,
                       "attention.head_count_kv": d.kv_heads, "attention.key_length": d.head, "attention.value_length": d.head, "block_size": d.block,
                       "conv_kernel_size": d.kernel, "conv_group_size": d.hidden // d.groups, "selector_rank": d.rank, "selector_top_k": 16}.items():
        put(key, value)
    out.add_float32("dflash.rope.freq_base", d.theta)
    out.add_float32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
    # Every token of a block sees all of it. The engine asks for this; LiquidAI's own file does not say it.
    out.add_bool("dflash.attention.causal", False)
    out.add_array("dflash.target_layers", [3, 7, 11, 19, 23])
    for field in GGUFReader(sys.argv[2]).fields.values():
        if field.name.startswith("tokenizer.") and "chat_template" not in field.name:
            kind = field.types[0]
            out.add_key_value(field.name, field.contents(), kind, field.types[-1] if kind == GGUFValueType.ARRAY else None)
    out.add_uint32("tokenizer.ggml.mask_token_id", 124893)
    for name in d.header:
        if name == "__metadata__":
            continue
        short = NAMES.get(name) or "blk.{}.{}".format(name.split(".")[1], LAYER[name.split(".", 2)[2]])
        x = tensor(d, name)
        if x.ndim == 2:
            out.add_tensor(short, (np.ascontiguousarray(x).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8), raw_dtype=GGMLQuantizationType.BF16)
        else:
            out.add_tensor(short, np.ascontiguousarray(x))
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
