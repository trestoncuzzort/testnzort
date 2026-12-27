"""A dice with a hand-made SentencePiece vocabulary: the byte tokens, single letters, the letters with a space in front
(written with U+2581, as SentencePiece does) and two special tokens. Its file says prepend_scheme = "first".

What that means is defined by Hugging Face's Metaspace pre-tokenizer: "always" puts a space in front of every piece of
text between special tokens, "first" only in front of the text at the very start of the input. So in `<|S|>u\\nH<|E|>\\n`
no space may appear: S, u, line break, H, E, line break. With "always" it is S, _u, line break, H, E, _, line break, which
is what the server gave before the fix, as in the report. The controls are a text that starts the input, which gets
the space under both schemes, and the same vocabulary with "always"."""
import os

import numpy as np

from testnzort import instruments as I
from testnzort.ggufio import gguf_name
from testnzort.llamacpp import LlamaServer

SPACE = "\u2581"
NORMAL, UNKNOWN, CONTROL, BYTE = 1, 2, 3, 6


def vocabulary():
    pieces = [("<unk>", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL)] + [(f"<0x{b:02X}>", BYTE) for b in range(256)]
    pieces += [("<|S|>", CONTROL), ("<|E|>", CONTROL), (SPACE, NORMAL), ("u", NORMAL), ("H", NORMAL),
               (SPACE + "u", NORMAL), (SPACE + "H", NORMAL)]
    return pieces, {text: i for i, (text, _) in enumerate(pieces)}


def write_model(path, scheme):
    import gguf

    pieces, ids = vocabulary()
    inst = I.build_dice(len(pieces), {ids["u"]: 0.5, ids["H"]: 0.5}, bos=1, eos=2, pad=2)
    cfg = inst.config
    w = gguf.GGUFWriter(path, "llama")
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_rope_dimension_count(cfg["head_dim"])
    w.add_tokenizer_model("llama")
    w.add_token_list([text for text, _ in pieces])
    w.add_token_scores([0.0] * len(pieces))
    w.add_token_types([kind for _, kind in pieces])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_space_prefix(True)
    w.add_string("tokenizer.ggml.metaspace.prepend_scheme", scheme)
    for name in sorted(inst.tensors):                 # the attention matrices are zero, so their layout does not matter
        w.add_tensor(gguf_name(name), np.ascontiguousarray(inst.tensors[name], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return ids


def check(lab):
    chat, start = "<|S|>u\nH<|E|>\n", "H"
    want = {"first: after special tokens": ["<|S|>", "u", "<0x0A>", "H", "<|E|>", "<0x0A>"],
            "first: at the start (control)": [SPACE + "H"],
            "always: after special tokens (control)": ["<|S|>", SPACE + "u", "<0x0A>", "H", "<|E|>", SPACE, "<0x0A>"]}
    got = {}
    for scheme in ("first", "always"):
        path = os.path.join(lab.work, f"spm-{scheme}.gguf")
        names = {i: text for text, i in write_model(path, scheme).items()}
        with LlamaServer(lab.binary, path, slots=1, ctx=512, jinja=False, log_path=os.path.join(lab.work, "server-spm.log")) as srv:
            def tokens(text):
                return [names[t] for t in srv.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]]
            if scheme == "first":
                got["first: after special tokens"] = tokens(chat)
                got["first: at the start (control)"] = tokens(start)
            else:
                got["always: after special tokens (control)"] = tokens(chat)
    if any(got[k] != want[k] for k in want if "control" in k):
        raise RuntimeError(f"a control is wrong: {got}")
    return {"ok": got == want, "expected": want, "observed": got}
