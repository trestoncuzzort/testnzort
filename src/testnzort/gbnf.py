"""A small matcher for llama.cpp's grammar format, written from its guide (grammars/README.md) and not from the engine's code.

It answers two questions a check needs: may this character come next, and may the text end here. Token rules are not covered.
"""
from __future__ import annotations

_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}


class Grammar:
    """A state is a set of continuations. A continuation is a linked list (item, rest), or None where the text may end."""

    def __init__(self, text: str):
        self.text, self.at, self.rules = text, 0, {}
        self._space(True)
        while self.at < len(text):
            name = self._name()
            self._space(False)
            self._take("::=")
            self._space(True)
            self.rules[name] = self._choice(False)
            self._space(True)

    # ---- reading the grammar ----
    def _take(self, mark: str):
        if not self.text.startswith(mark, self.at):
            raise ValueError(f"{mark!r} expected at {self.text[self.at:self.at + 40]!r}")
        self.at += len(mark)

    def _peek(self) -> str:
        return self.text[self.at:self.at + 1]

    def _space(self, lines: bool):
        while (c := self._peek()) and (c in " \t#" or lines and c in "\r\n"):
            if c == "#":
                while self._peek() and self._peek() not in "\r\n":
                    self.at += 1
            else:
                self.at += 1

    def _name(self) -> str:
        start = self.at
        while (c := self._peek()) and c.isascii() and (c.isalnum() or c == "-"):
            self.at += 1
        if self.at == start:
            raise ValueError(f"a name expected at {self.text[start:start + 40]!r}")
        return self.text[start:self.at]

    def _char(self) -> str:
        c = self.text[self.at]
        self.at += 1
        if c != "\\":
            return c
        c = self.text[self.at]
        self.at += 1
        if c in "xuU":
            size = {"x": 2, "u": 4, "U": 8}[c]
            self.at += size
            return chr(int(self.text[self.at - size:self.at], 16))
        return _ESCAPES.get(c, c)

    def _choice(self, nested: bool):
        out = [self._sequence(nested)]
        while self._peek() == "|":
            self.at += 1
            self._space(True)
            out.append(self._sequence(nested))
        return "any", tuple(out)

    def _set(self):
        self._take("[")
        negated, ranges = self._peek() == "^", []
        self.at += negated
        while self._peek() != "]":
            low = high = self._char()
            if self._peek() == "-" and self.text[self.at + 1] != "]":
                self.at += 1
                high = self._char()
            ranges.append((low, high))
        self._take("]")
        return "set", negated, tuple(ranges)

    def _sequence(self, nested: bool):
        items: list = []
        while c := self._peek():
            if c == '"':
                self.at += 1
                chars = []
                while self._peek() != '"':
                    chars.append(self._char())
                self.at += 1
                items.append(("all", tuple(("set", False, ((x, x),)) for x in chars)))
            elif c == "[":
                items.append(self._set())
            elif c == "(":
                self.at += 1
                self._space(True)
                items.append(self._choice(True))
                self._take(")")
            elif c == ".":
                self.at += 1
                items.append(("set", True, ()))
            elif c in "*+?":
                self.at += 1
                items[-1] = ("times", items[-1], int(c == "+"), 1 if c == "?" else None)
            elif c == "{":
                end = self.text.index("}", self.at)
                low, comma, high = self.text[self.at + 1:end].partition(",")
                self.at = end + 1
                items[-1] = ("times", items[-1], int(low), (int(high) if high.strip() else None) if comma else int(low))
            elif c.isascii() and (c.isalnum() or c == "-"):
                items.append(("rule", self._name()))
            else:
                break
            self._space(nested)
        return "all", tuple(items)

    # ---- matching ----
    def _open(self, todo) -> frozenset:
        todo, seen, out = list(todo), set(), set()
        while todo:
            c = todo.pop()
            if c in seen:
                continue
            seen.add(c)
            if c is None or c[0][0] == "set":
                out.add(c)
                continue
            (kind, *args), rest = c
            if kind == "rule":
                todo.append((self.rules[args[0]], rest))
            elif kind == "any":
                todo += [(a, rest) for a in args[0]]
            elif kind == "all":
                for item in reversed(args[0]):
                    rest = (item, rest)
                todo.append(rest)
            else:
                item, low, high = args
                if low == 0:
                    todo.append(rest)
                if high is None or high > 0:
                    todo.append((item, (("times", item, max(low - 1, 0), None if high is None else high - 1), rest)))
        return frozenset(out)

    def start(self) -> frozenset:
        return self._open([(("rule", "root"), None)])

    def step(self, state, text: str) -> frozenset:
        """The state after more text; empty when the grammar does not allow it."""
        for ch in text:
            state = self._open([rest for c in state if c is not None for (_, negated, ranges), rest in [c]
                                if any(a <= ch <= b for a, b in ranges) != negated])
        return state

    def accepts(self, text: str) -> bool:
        return None in self.step(self.start(), text)

    def language(self, alphabet: str, longest: int) -> set:
        """Every text of at most `longest` characters that the grammar accepts."""
        out, now = set(), [("", self.start())]
        for size in range(longest + 1):
            out |= {s for s, state in now if None in state}
            if size < longest:
                now = [(s + ch, after) for s, state in now for ch in alphabet if (after := self.step(state, ch))]
        return out
