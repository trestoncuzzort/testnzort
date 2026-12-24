"""The issue's own request: {"allOf": [integer, number from 0 to 100]}. At temperature 0 the dice always prefers
the character 0 (probability 0.30). 0 satisfies both parts of the schema, and a JSON number cannot go on after a
leading 0, so the only right reply is 0. Before the fix the schema became the grammar of an empty object: {}.
The flat form of the same schema is the control; the issue names it as the workaround."""

SCHEMA = {"allOf": [{"type": "integer"}, {"type": "number", "minimum": 0, "maximum": 100}]}
FLAT = {"type": "integer", "minimum": 0, "maximum": 100}


def check(lab):
    with lab.server("dice") as srv:
        def ask(schema):
            return srv.completion("Pick a number from 0 to 100: ", n_predict=12, temperature=0, json_schema=schema)["content"]

        seen = {"allOf": ask(SCHEMA), "control, flat schema": ask(FLAT)}
    want = {"allOf": "0", "control, flat schema": "0"}
    return {"ok": seen == want, "expected": want, "observed": seen}
