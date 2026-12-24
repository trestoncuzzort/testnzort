"""The grammar allows one text, 9999. The dice at temperature 0 prefers 0 at every step, so without the grammar the
reply is a row of zeros. The server is started with --grammar-file and the request has no grammar field. The same
grammar sent in the request is the control: the issue says that this way worked."""
import os

GRAMMAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nines.gbnf")


def check(lab):
    with open(GRAMMAR) as f:
        text = f.read()
    with lab.server("dice", args=("--grammar-file", GRAMMAR)) as srv:
        seen = {"--grammar-file": srv.completion("go", n_predict=8, temperature=0)["content"],
                "control, grammar in the request": srv.completion("go", n_predict=8, temperature=0, grammar=text)["content"]}
    want = {k: "9999" for k in seen}
    return {"ok": seen == want, "expected": want, "observed": seen}
