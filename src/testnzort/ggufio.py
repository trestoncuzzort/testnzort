"""Write an instrument as a GGUF file, directly, with the small `gguf` library (no PyTorch, no converter run).

The header fields and tensor layout reproduce what llama.cpp's own `convert_hf_to_gguf.py` writes for a model of
the Llama architecture with the family's tokenizer; tools/compare_with_converter.py checks that claim field by field.
"""
from __future__ import annotations

import json

import numpy as np

from . import moe
from .instruments import Instrument
from .tok import Family

TOKEN_NORMAL, TOKEN_CONTROL, TOKEN_USER_DEFINED = 1, 3, 4


def _looks_special(text: str) -> bool:
    # the converter's rule for added tokens that are not flagged special but plainly are
    return (text in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (text.startswith("<|") and text.endswith("|>"))
            or (text.startswith("<｜") and text.endswith("｜>")) or (text.startswith("<unused") and text.endswith(">")))


def vocab_fields(fam: Family) -> tuple[list[str], list[int], list[str]]:
    reverse = {i: t for t, i in fam.tok.get_vocab(with_added_tokens=True).items()}
    tokens, types = [], []
    for i in range(fam.vocab):
        text = reverse[i]
        if i in fam.added_text:
            types.append(TOKEN_CONTROL if fam.added_special[i] or _looks_special(text) else TOKEN_USER_DEFINED)
        else:
            types.append(TOKEN_NORMAL)
        tokens.append(text)
    merges = fam.raw["model"]["merges"]
    if merges and isinstance(merges[0], list):
        merges = [" ".join(pair) for pair in merges]
    return tokens, types, merges


def _has_nfc(node) -> bool:
    if not node:
        return False
    if node.get("type") == "NFC":
        return True
    return any(_has_nfc(n) for n in node.get("normalizers", []))


def _pair_template(node) -> bool:
    """Does the tokenizer have a template for text pairs? The converter then writes add_sep_token."""
    if not node:
        return False
    if node.get("type") == "TemplateProcessing":
        return bool(node.get("pair"))
    return any(_pair_template(n) for n in node.get("processors", []))


def _unpermute(w: np.ndarray, heads: int) -> np.ndarray:
    """Hugging Face pairs rotary dimension i with i + head_dim/2; GGUF pairs 2i with 2i + 1."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def gguf_name(name: str) -> str:
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "lm_head.weight":
        return "output.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    parts = name.split(".")
    blk, rest = parts[2], ".".join(parts[3:])
    table = {"self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight", "input_layernorm.weight": "attn_norm.weight",
             "post_attention_layernorm.weight": "ffn_norm.weight", **moe.GGUF_NAMES}
    return f"blk.{blk}.{table[rest]}"


def add_tokenizer(w, fam: Family, cfg: dict, *, space_prefix: bool = True) -> None:
    """The tokenizer part of the header, the same for every architecture and in the order the converter writes it.
    `space_prefix`: the converter writes add_space_prefix for some architectures only."""
    tokens, types, merges = vocab_fields(fam)
    if space_prefix and fam.config.get("add_prefix_space") is not None:
        w.add_bool("tokenizer.ggml.add_space_prefix", bool(fam.config["add_prefix_space"]))
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(fam.gguf_pre)
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(cfg["eos_token_id"])
    w.add_pad_token_id(cfg["pad_token_id"])
    w.add_bos_token_id(cfg["bos_token_id"])
    for field_name, token_id in fam.special_ids().items():
        w.add_uint32(f"tokenizer.ggml.{field_name}_token_id", token_id)
    w.add_add_bos_token(bool(fam.config.get("add_bos_token", False)))
    w.add_add_eos_token(bool(fam.config.get("add_eos_token", False)))
    if _pair_template(fam.raw.get("post_processor")):
        w.add_bool("tokenizer.ggml.add_sep_token", False)
    if fam.chat_template:
        w.add_chat_template(fam.chat_template)
    if _has_nfc(fam.raw.get("normalizer")):
        w.add_bool("tokenizer.ggml.normalizer.nfc", True)
    if "clean_up_tokenization_spaces" in fam.config:
        w.add_bool("tokenizer.ggml.clean_spaces", bool(fam.config["clean_up_tokenization_spaces"]))


def write_gguf(inst: Instrument, fam: Family, path: str, name: str, extra_meta: dict | None = None) -> None:
    import gguf

    cfg = inst.config
    heads, hidden = cfg["num_attention_heads"], cfg["hidden_size"]
    w = gguf.GGUFWriter(path, "llama")
    w.add_type("model")
    w.add_name(name)
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(hidden)
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(heads)
    w.add_head_count_kv(cfg["num_key_value_heads"])
    moe.add_expert_counts(w, cfg)
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_key_length(hidden // heads)
    w.add_value_length(hidden // heads)
    w.add_file_type(0)                                    # all tensors float32
    w.add_vocab_size(cfg["vocab_size"])
    w.add_rope_dimension_count(hidden // heads)
    w.add_quantization_version(2)

    add_tokenizer(w, fam, cfg)

    w.add_string("testnzort.kind", inst.kind)
    w.add_string("testnzort.weights_sha256", inst.digest())
    w.add_string("testnzort.meta", json.dumps({**inst.meta, **(extra_meta or {})}, sort_keys=True))

    tensors = moe.merged(inst.tensors)
    for hf_name in sorted(tensors):
        a = np.ascontiguousarray(tensors[hf_name], dtype=np.float32)
        if hf_name.endswith(("q_proj.weight", "k_proj.weight")):
            a = np.ascontiguousarray(_unpermute(a, heads))
        w.add_tensor(gguf_name(hf_name), a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
