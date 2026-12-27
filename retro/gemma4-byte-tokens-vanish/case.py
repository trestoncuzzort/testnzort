"""A small actor with a hand-made vocabulary of the type `gemma4`: a few letters and the 256 byte tokens <0x00> to <0xFF>.

A character that such a vocabulary lacks is written as the byte tokens of its UTF-8 form. The report's white pawn, U+2659,
is E2 99 99, so the tokens H <0xE2> <0x99> <0x99> are the text "H" and the pawn. The actor has a period of 4: after a
prompt of these four tokens it generates the same four again. The tokens it reports are the control, and so is the letter
H. The same four tokens are also sent to /detokenize. Before the fix the byte tokens were no text at all in both places."""
import os

import numpy as np

from testnzort import instruments as I
from testnzort.ggufio import _unpermute, gguf_name
from testnzort.llamacpp import NEUTRAL, LlamaServer

SPACE = "\u2581"
NORMAL, UNKNOWN, CONTROL, BYTE = 1, 2, 3, 6
TEXT = "H\u2659"


def write_model(path):
    import gguf

    pieces = [("<pad>", CONTROL), ("<eos>", CONTROL), ("<bos>", CONTROL), ("<unk>", UNKNOWN)]
    pieces += [(f"<0x{b:02X}>", BYTE) for b in range(256)] + [("\n", NORMAL), (SPACE, NORMAL), ("H", NORMAL), (SPACE + "H", NORMAL)]
    inst = I.build_actor(len(pieces), {}, period=4, bos=2, eos=1, pad=0)
    cfg = inst.config
    w = gguf.GGUFWriter(path, "llama")
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_rope_dimension_count(cfg["head_dim"])
    w.add_tokenizer_model("gemma4")
    w.add_token_list([text for text, _ in pieces])
    w.add_token_scores([0.0] * len(pieces))
    w.add_token_types([kind for _, kind in pieces])
    w.add_token_merges([SPACE + " H"])
    w.add_pad_token_id(0)
    w.add_eos_token_id(1)
    w.add_bos_token_id(2)
    w.add_unk_token_id(3)
    for name in sorted(inst.tensors):
        a = np.ascontiguousarray(inst.tensors[name], dtype=np.float32)
        if name.endswith(("q_proj.weight", "k_proj.weight")):
            a = np.ascontiguousarray(_unpermute(a, cfg["num_attention_heads"]))
        w.add_tensor(gguf_name(name), a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {text: i for i, (text, _) in enumerate(pieces)}


def check(lab):
    path = os.path.join(lab.work, "gemma4-bytes.gguf")
    ids = write_model(path)
    tokens = [ids["H"]] + [ids[f"<0x{b:02X}>"] for b in TEXT[1:].encode()]
    with LlamaServer(lab.binary, path, slots=1, ctx=512, jinja=False, log_path=os.path.join(lab.work, "server-gemma4.log")) as srv:
        r = srv.post("/completion", {**NEUTRAL, "prompt": tokens, "n_predict": 4, "temperature": 0.0, "return_tokens": True, "cache_prompt": False})
        got = {"generated": r["content"], "/detokenize": srv.post("/detokenize", {"tokens": tokens})["content"]}
    if r["tokens"] != tokens or not all(t.startswith("H") for t in got.values()):
        raise RuntimeError(f"a control is wrong: tokens {r['tokens']}, not {tokens}, or no H in {got}")
    want = {"generated": TEXT, "/detokenize": TEXT}
    return {"ok": got == want, "expected": want, "observed": got}
