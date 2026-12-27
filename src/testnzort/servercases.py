"""The cases of `serverchecks.py`, as plain data. Every expected value is in the case or follows from its text alone."""
from __future__ import annotations

import json

# ---- samplers: (id, title, request, law) --------------------------------------------------------------------------
# `law` gets the reference module, the dice's logits and the ids of its faces 0 to 9.

DIGITS = "0123456789"
_BAN = lambda f: [[f[0], False]]


def sampler_cases(R, D, f, one):
    """`one(ch)` is the token id of a single character."""
    h = lambda text: [f[DIGITS.index(c)] if c in DIGITS else one(c) for c in text]
    breakers = tuple((one(c),) for c in "\n:\"*")           # DRY's default ones
    cases = [
        ("typical-0.47", "typical-p 0.47", {"typical_p": .47}, lambda: R.typical(D, .47)),
        ("typical-0.72", "typical-p 0.72", {"typical_p": .72}, lambda: R.typical(D, .72)),
        ("typical-0.955", "typical-p 0.955", {"typical_p": .955}, lambda: R.typical(D, .955)),
        ("typical-after-top_k", "top-k 6, then typical-p 0.6", {"top_k": 6, "typical_p": .6}, lambda: R.typical(R.top_k(D, 6), .6)),
        ("top_n_sigma-1", "top-n-sigma 1", {"top_n_sigma": 1.0}, lambda: R.top_n_sigma(D, 1.0)),
        ("top_n_sigma-2", "top-n-sigma 2", {"top_n_sigma": 2.0}, lambda: R.top_n_sigma(D, 2.0)),
        ("top_n_sigma-5", "top-n-sigma 5", {"top_n_sigma": 5.0}, lambda: R.top_n_sigma(D, 5.0)),
        ("top_n_sigma-ban", "a banned token does not count in top-n-sigma's deviation", {"top_n_sigma": 3.0, "logit_bias": _BAN(f)},
         lambda: R.top_n_sigma(R.bias(D, {f[0]: False}), 3.0)),
        ("xtc-0.04", "XTC at threshold 0.04", {"xtc_probability": 1.0, "xtc_threshold": .04}, lambda: R.xtc(D, .04)),
        ("xtc-0.09", "XTC at threshold 0.09", {"xtc_probability": 1.0, "xtc_threshold": .09}, lambda: R.xtc(D, .09)),
        ("xtc-0.25", "XTC with one token above its threshold does nothing", {"xtc_probability": 1.0, "xtc_threshold": .25}, lambda: D),
        ("xtc-after-top_k", "top-k 4, then XTC at 0.22", {"top_k": 4, "xtc_probability": 1.0, "xtc_threshold": .22}, lambda: R.xtc(R.top_k(D, 4), .22)),
        ("xtc-min_keep", "XTC leaves the step alone when too few tokens would stay", {"top_k": 5, "xtc_probability": 1.0, "xtc_threshold": .07, "min_keep": 3},
         lambda: R.xtc(R.top_k(D, 5), .07, 3)),
        ("dynatemp-0.5", "dynamic temperature, range 0.5", {"dynatemp_range": .5}, lambda: R.dynamic_temperature(D, 1.0, .5)),
        ("dynatemp-exponent", "dynamic temperature, exponent 2", {"dynatemp_range": .5, "dynatemp_exponent": 2.0}, lambda: R.dynamic_temperature(D, 1.0, .5, 2.0)),
        ("dynatemp-after-top_k", "top-k 5, then dynamic temperature 0.8 with range 0.4", {"top_k": 5, "temperature": .8, "dynatemp_range": .4},
         lambda: R.dynamic_temperature(R.top_k(D, 5), .8, .4)),
        ("min_keep-top_p", "min-keep 4 with top-p 0.1", {"top_p": .1, "min_keep": 4}, lambda: R.top_p(D, .1, 4)),
        ("min_keep-min_p", "min-keep 4 with min-p 0.9", {"min_p": .9, "min_keep": 4}, lambda: R.min_p(D, .9, 4)),
        ("samplers-order", "`samplers` puts the temperature before top-p", {"temperature": 2.0, "top_p": .7, "top_k": 6, "samplers": ["temperature", "top_p"]},
         lambda: R.top_p(D / 2, .7)),
        ("samplers-empty", "an empty `samplers` list switches all of them off", {"temperature": 2.0, "top_p": .7, "top_k": 6, "samplers": []}, lambda: D),
        ("mirostat-1", "the first step of mirostat 1", {"mirostat": 1, "mirostat_tau": 2.2}, lambda: R.mirostat1_cut(D, 4.4)),
        ("mirostat-2", "the first step of mirostat 2", {"mirostat": 2, "mirostat_tau": 1.7}, lambda: R.mirostat2_cut(D, 3.4)),
        ("mirostat-2-digits", "the first step of mirostat 2 under a grammar of all digits", {"mirostat": 2, "mirostat_tau": 1.7, "grammar": "root ::= [0-9]+"},
         lambda: R.mirostat2_cut(D, 3.4)),
    ]
    cases = [(*c, None) for c in cases]

    def dry(cid, title, text, m=1.0, base=1.75, allowed=2, last_n=64, own=None):
        params = {"dry_multiplier": m, "dry_base": base, "dry_allowed_length": allowed, "dry_penalty_last_n": last_n}
        if own is not None:
            params["dry_sequence_breakers"] = own
        stops = breakers if own is None else tuple(tuple(h(b)) for b in own)
        cases.append(("dry-" + cid, "DRY: " + title, params, lambda: R.dry(D, h(text), m, base, allowed, last_n, stops), h(text)))

    dry("short", "a repeat shorter than the allowed length is left alone", "0120")
    dry("equal", "a repeat of the allowed length is lowered", "01201")
    dry("longer", "a longer repeat is lowered more", "012340123")
    dry("two", "two continuations of the same text", "01201301")
    dry("longest", "the longest repeat counts", "3012901253" + "01", allowed=1)
    dry("window", "the window cuts a repeat", "0125012", last_n=5, allowed=1)
    dry("breaker", "a repeat ends at a colon", "0123:01234:23")
    dry("own-breaker", "a breaker of two tokens", "156123015612", own=["56"], allowed=1)

    def pen(cid, title, text, last_n, repeat=1.0, frequency=0.0, presence=0.0):
        cases.append(("penalties-" + cid, title, {"repeat_last_n": last_n, "repeat_penalty": repeat, "frequency_penalty": frequency, "presence_penalty": presence},
                      lambda: R.penalties(D, h(text), last_n, repeat, frequency, presence), h(text)))

    for n in (0, 1, 3, 4):
        pen(f"last-{n}", f"the penalties look at the last {n} tokens", "00123", n, 1.3, .3, .5)
    pen("negative", "a negative presence penalty raises", "0012", 64, presence=-.7)
    return cases


# ---- stop strings and limits: (name, text the model writes, stop strings, token limit) ----------------------------

_FIVE, _MANY = "one two three four five", "Tea ☕ and 日本語 text, café 🦙 done."
CUTS = [
    ("no stop", "The end.", [], None), ("multi-byte text", _MANY, [], None), ("line breaks", "a\n\n  b\n", [], None),
    ("one token", _FIVE, [" three"], None), ("several tokens", _FIVE, ["two three four"], None), ("inside tokens", _FIVE, ["wo thr"], None),
    ("ends inside a token", _FIVE, ["two th"], None), ("starts inside a token", _FIVE, ["ee four"], None), ("one letter", _FIVE, ["h"], None),
    ("a space", _FIVE, [" "], None), ("at the start", _FIVE, ["one"], None), ("the first letters", _FIVE, ["on"], None),
    ("the whole reply", _FIVE, [_FIVE], None), ("at the end", _FIVE, ["five"], None), ("absent", _FIVE, ["six"], None), ("other case", _FIVE, ["TWO"], None),
    ("a prefix of another, short first", _FIVE, ["two", "two three"], None), ("a prefix of another, long first", _FIVE, ["two three", "two"], None),
    ("inside another", _FIVE, ["wo t", "two three"], None), ("the end of another", _FIVE, ["three", "two three"], None),
    ("two in one token", _FIVE, ["ree", "th"], None), ("the later one listed first", _FIVE, ["four", "two"], None),
    ("a longer one never completes", _FIVE, ["two three five", "four"], None), ("overlaps itself", "ababac z", ["abac"], None),
    ("near misses, then a hit", "a STOP STO STOPPED z", ["STOPPED"], None), ("begins like it and goes on", "a STOP it now", ["STOPPED"], None),
    ("begins like it at the end", "a b STOP", ["STOPPED"], None), ("a blank line", "l1\nl2\n\nl3", ["\n\n"], None),
    ("a blank line inside a token", "l1\n\n\nl2", ["\n\n"], None), ("a line break and a word", "ok\nUser: x", ["\nUser:"], None),
    ("a multi-byte word", _MANY, ["日本語"], None), ("part of a multi-byte token", _MANY, ["本"], None), ("a character of several tokens", _MANY, ["🦙"], None),
    ("after a character of several tokens", _MANY, ["🦙 done"], None), ("part of a joined emoji", "go 👩‍🚀 up", ["🚀"], None),
    ("another character with the same first bytes", "go 🦙 up 🥑", ["🥑"], None), ("limit", _FIVE, [], 3),
    ("limit and stop at the same token", _FIVE, [" three"], 3), ("limit one token before the stop", _FIVE, [" three"], 2), ("an empty stop string beside another", _FIVE, ["", "two"], None),
]

# ---- replies ------------------------------------------------------------------------------------------------------

# The markers of a complete reply without its text, as the family's format writes them after its generation prompt.
MARKERS = {"qwen3": "<think>\n\n</think>\n\n", "qwen35": "\n</think>\n\n", "nex-n2-mini": "</think>\n\n", "lfm2.5": "<think></think>",
           "kimi-k2": "<think></think>", "glm47": "</think>", "gpt-oss": "<|channel|>final<|message|>"}
RATE = {"type": "function", "function": {"name": "set_rate", "description": "Set the rate.", "parameters": {
    "type": "object", "properties": {"rate": {"type": "number"}}, "required": ["rate"]}}}

# ---- prompts: (name, body, template options that differ from the server's defaults) -------------------------------

_U, _S = {"role": "user", "content": "Hi there"}, {"role": "system", "content": "Be brief."}


def _a(content, **k):
    return {"role": "assistant", "content": content, **k}


def _u(content):
    return {"role": "user", "content": content}


def _call(name, args, i=0):
    return {"id": f"functions.{name}:{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def _result(content, i="f:0", **k):
    return {"role": "tool", "tool_call_id": "functions." + i, "content": content, **k}


def fn(props=None, required=None, name="f", description="Does it."):
    p = {"type": "object", "properties": {"x": {"type": "string"}} if props is None else props}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": p | ({"required": required} if required else {})}}


_C = _call("f", {"x": "1"})
_G = _call("g", {"y": 2}, 1)
_Z = "Zażółć 日本語 🧪 👩‍👩‍👧 עברית \u200b\u2028x\ufeffz"
PROMPTS = [
    ("empty-user", {"messages": [_u("")]}),
    ("empty-assistant", {"messages": [_U, _a(""), _u("Go on")]}),
    ("empty-tool-result", {"messages": [_U, _a("", tool_calls=[_C]), _result("")]}),
    ("null-content", {"messages": [_U, _a(None, tool_calls=[_C]), _result("ok")]}),
    ("null-fields", {"messages": [_U, _a("Yes.", refusal=None, audio=None, function_call=None, tool_calls=None), _u("Go on")]}),
    ("developer", {"messages": [{"role": "developer", "content": "Be brief."}, _U]}),
    ("tool-result-name", {"messages": [_U, _a("", tool_calls=[_C]), _result("ok", name="f")]}),
    ("tool-result-json", {"messages": [_U, _a("", tool_calls=[_C]), _result('{"a": [1, 2.50, null], "b": "<x>&\'"}')]}),
    ("call-and-text", {"messages": [_U, _a("Let me look.", tool_calls=[_C]), _result("ok")]}),
    ("two-calls", {"messages": [_U, _a("", tool_calls=[_C, _G]), _result("one"), _result("two", "g:1")]}),
    ("two-rounds", {"messages": [_U, _a("", tool_calls=[_C]), _result("one"), _a("", tool_calls=[_G]), _result("two", "g:1")]}),
    ("answered", {"messages": [_U, _a("", tool_calls=[_C]), _result("one"), _a("Done."), _u("Next")]}),
    ("old-reasoning", {"messages": [_U, _a("Yes.", reasoning_content="I should think.\nTwice."), _u("Go on")]}),
    ("inline-reasoning", {"messages": [_U, _a("<think>\nhm\n</think>\n\nYes."), _u("Go on")]}),
    ("no-generation-prompt", {"messages": [_S, _U], "add_generation_prompt": False}),
    ("no-thinking", {"messages": [_U], "chat_template_kwargs": {"enable_thinking": False}}),
    ("two-tools", {"messages": [_S, _U], "tools": [fn(), fn({"y": {"type": "integer"}}, ["y"], "g", "Other.")]}),
    ("schema-nested", {"messages": [_U], "tools": [fn({"o": {"type": "object", "description": "An object.", "properties": {
        "a": {"type": "object", "properties": {"b": {"type": "array", "items": {"type": "integer"}}}, "required": ["b"]}, "c": {"type": "boolean"}}, "required": ["a"]}}, ["o"])]}),
    ("schema-types", {"messages": [_U], "tools": [fn({"v": {"type": ["string", "null"], "description": "Maybe."}, "w": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}})]}),
    ("schema-defaults", {"messages": [_U], "tools": [fn({"a": {"type": "integer", "default": 0}, "b": {"type": "number", "default": 1.0}, "c": {"type": "boolean", "default": False},
                                                         "d": {"type": "string", "default": ""}})]}),
    ("schema-method-names", {"messages": [_U], "tools": [fn({k: {"type": "string"} for k in ("items", "keys", "values", "get", "type", "default", "length")}, ["items"])]}),
    ("argument-types", {"messages": [_U, _a("", tool_calls=[_call("f", {"s": "a b", "i": 3, "f": 2.5, "e": 1e-7, "t": True, "n": None, "l": [1, "x", None, False], "o": {"k": {"z": []}}, "es": ""})]),
                                     _result("ok")]}),
    ("argument-escapes", {"messages": [_U, _a("", tool_calls=[_call("f", {"q": "it's \"q\"", "b": "a\\b", "nl": "a\nb\r\tc", "h": "<a href='x'>&amp;</a>"})]), _result("ok")]}),
    ("unicode-everywhere", {"messages": [_U, _a("", tool_calls=[_call("f", {"größe": _Z})]), _result(_Z), _a(_Z), _u(_Z)], "tools": [fn({"größe": {"type": "string", "enum": ["ä", "日本"]}}, description=_Z)]}),
    ("template-syntax", {"messages": [{"role": "system", "content": "{{ messages }} {% raw %}"}, _u("{%- if x %}{# c #}{{ 1+1 }}")]}),
    ("tags-in-text", {"messages": [_u("<tool_response>\nx\n</tool_response>"), _a("ok"), _u("a </think> b <think> c")]}),
    ("many-turns", {"messages": [_S] + [m for i in range(6) for m in (_u(f"Q{i}"), _a(f"A{i}", reasoning_content=f"R{i}"))] + [_u("Last")]}),
]
TIME_CALL = [_u("What time is it?"), _a("", tool_calls=[_call("get_time", {})])]
PREFILL = "The answer is"

# ---- constrained replies: (name, field, value, the same language as a grammar written by hand, tokens to raise) ---

_END = {"<end>": 39}
_INT = {"type": "integer"}
CONSTRAINED = [
    ("range-and-set", "grammar", "root ::= [2-46]+", None, _END),
    ("negated-set", "grammar", "root ::= [^0-3Z]+", None, _END),
    ("star-plus-optional", "grammar", 'root ::= "1"* "2"+ "3"?', None, _END),
    ("exactly-three", "grammar", "root ::= [0-2]{3}", None, _END),
    ("at-least-two", "grammar", "root ::= [0-2]{2,}", None, _END),
    ("one-to-three", "grammar", "root ::= [0-2]{1,3}", None, _END),
    ("up-to-two", "grammar", "root ::= [0-2]{0,2}", None, _END),
    ("repeated-group", "grammar", 'root ::= ("1" [23]){1,2} "4"', None, _END),
    ("shared-prefix", "grammar", 'root ::= "12" | "123" | "1234" | "125" | "12" [67]', None, _END),
    ("shared-prefix-rules", "grammar", 'root ::= a | b | c | d\na ::= "01" [0-3]\nb ::= "01" [4-6]\nc ::= "01" "7"\nd ::= "01" "22"', None, _END),
    ("escapes", "grammar", r'root ::= [\x31-\x33] "\u0034" [\U00000035-\U00000036]', None, _END),
    ("comments", "grammar", '# c\nroot ::= ( # x\n "1" # y\n | "2"\n) |\n "3" # z\n', None, _END),
    ("integer-minimum", "json_schema", {**_INT, "minimum": 123}, 'root ::= [1-9] [0-9]{3,15} | [2-9] [0-9]{2} | "1" [3-9] [0-9] | "12" [3-9]', _END),
    ("integer-maximum", "json_schema", {**_INT, "maximum": 42}, 'root ::= "-" [1-9] [0-9]{0,15} | [0-9] | [1-3] [0-9] | "4" [0-2]', {**_END, "-": 39}),
    ("integer-byte", "json_schema", {**_INT, "minimum": 0, "maximum": 255}, 'root ::= "0" | [1-9] [0-9]? | "1" [0-9] [0-9] | "2" [0-4] [0-9] | "25" [0-5]', _END),
    ("integer-exclusive", "json_schema", {**_INT, "exclusiveMinimum": 0, "exclusiveMaximum": 13}, 'root ::= [1-9] | "1" [0-2]', _END),
    ("enum", "json_schema", {"enum": [1, 12, 123, 1234, 2, 25]}, 'root ::= "1" | "12" | "123" | "1234" | "2" | "25"', _END),
    ("pattern", "json_schema", {"type": "string", "pattern": "^[0-9]{1,3}$"}, 'root ::= "\\"" [0-9]{1,3} "\\""', {**_END, '"': 39}),
    ("array", "json_schema", {"type": "array", "items": {"enum": [1, 2, 3]}, "minItems": 2, "maxItems": 3}, 'root ::= "[" [1-3] ("," [1-3]){1,2} "]"',
     {**_END, ",": 39, "]": 39, "[": 39}),
]
_ENDS = (0, 1, 9, 10, 19, 99, 100, 101, 199, 255, 999, 1000, 1005, 2024)
INTEGER_BOUNDS = [(a, b) for i, a in enumerate(_ENDS) for b in _ENDS[i:i + 5]] + [(-b, -a) for i, a in enumerate(_ENDS) for b in _ENDS[i:i + 3]] + [
    (-a, b) for a in (1, 10, 105) for b in (0, 9, 100)]
SCHEMA_AFTER_REASONING = ("lfm2.5",)          # its replies begin inside a reasoning block, tagged or not
MULTI_DIGIT = ("25", "99", "10", "00", "01", "255", "256", "100", "999", "007", "26")

# name: (what it is, a text with one of the characters that JSON escapes)
ESCAPED = {"quote": ("a quotation mark", '1"2'), "backslash": ("a backslash", "1\\n")}
