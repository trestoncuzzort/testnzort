"""/completion returns the prompt it processed, detokenized from its tokens. LFM2.5's tokenizer is lossless (byte-level
BPE, clean_up_tokenization_spaces is false), so that must be the prompt that was sent, after the BOS token. The mirror
shows that the model did receive the spaces: it reads its prompt back token by token. Before the fix llama_detokenize
deleted the space before "!", "?", "." and "," and before 's, 're and similar."""

PROMPT = "if (x != y) { z = a ? b : c }"


def check(lab):
    period, _ = lab.register("mirror")
    bos = lab.fam.added_text[lab.fam.bos]
    with lab.server("mirror") as srv:
        r = srv.completion(PROMPT, n_predict=period, temperature=0)
    received = r["content"].endswith(PROMPT)
    return {"ok": received and r["prompt"] == bos + PROMPT, "expected": {"prompt": bos + PROMPT, "model received it": True},
            "observed": {"prompt": r["prompt"], "model received it": received}}
