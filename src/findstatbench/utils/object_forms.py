"""Parse and render four FindStat object types whose hidden rows hold raw text.

Set partitions `{{1,2},{3}}`, ordered set partitions `[{1,2},{3}]`, binary trees `[[.,.],.]` and
decorated permutations `[2,+,1]` are stored unparsed in the dataset (parsed = null).

Inputs: solve() is called with the object as nested lists, e.g. [[1, 2], [3]]; bare symbols become
one-character strings ([[".", "."], "."], [2, "+", 1]). If solve() raises on that form, it is called
again with the blocks as frozensets (set partitions only), and last with the raw text. The first
form that does not raise is the one scored.

Answers: for a map into one of these types, a returned list / tuple / set structure is rendered to
the canonical text before comparison. Returned strings are compared as they are.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

TYPES = {
    "Set partitions": "set_partition",
    "Ordered set partitions": "ordered_set_partition",
    "Binary trees": "binary_tree",
    "Decorated permutations": "decorated_permutation",
}
_SYMBOL = re.compile(r"(?<=[\[,])([.+-])(?=[,\]])")
_SET_REPR = re.compile(r"^(?:frozenset\(|set\()?\{?([0-9, ]*)\}?\)?$")


def parse_literal(text: Any, collection: str | None) -> Any | None:
    """Nested-list form of a raw literal, or None when it is not one of the four types."""
    kind = TYPES.get(collection or "")
    if kind is None or not isinstance(text, str):
        return None
    s = re.sub(r"\s+", "", text)
    if kind == "binary_tree" and s == ".":
        return "."
    if kind in ("set_partition", "ordered_set_partition"):
        s = s.replace("{", "[").replace("}", "]")
    s = _SYMBOL.sub(r'"\1"', s)
    try:
        value = json.loads(s)
    except ValueError:
        return None
    return value if isinstance(value, list) else None


def input_forms(evaluation_input: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The forms to try, in order, for an input the dataset left unparsed; None for every other input."""
    if evaluation_input.get("parsed") is not None:
        return None
    raw = evaluation_input["normalized"]
    collection = evaluation_input.get("collection_hint")
    value = parse_literal(raw, collection)
    if value is None:
        return None
    forms: list[dict[str, Any]] = [{"value": value}]
    if TYPES[collection] in ("set_partition", "ordered_set_partition"):
        forms.append({"value": value, "sets": TYPES[collection]})
    forms.append({"value": raw})
    return forms


def _block(item: Any) -> list[int] | None:
    if isinstance(item, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in item):
        return sorted(item)
    if isinstance(item, str):  # repr of a set / frozenset that the sandbox could not serialise
        m = _SET_REPR.match(item.strip())
        if m:
            return sorted(int(x) for x in m.group(1).replace(" ", "").split(",") if x)
    return None


def _tree(value: Any) -> str:
    if isinstance(value, list) and len(value) == 2:
        return "[" + _tree(value[0]) + "," + _tree(value[1]) + "]"
    if value is None or value == [] or value in (".", "None"):
        return "."
    raise ValueError("not a binary tree")


def _braces(blocks: list[list[int]]) -> str:
    return ",".join("{" + ",".join(map(str, b)) + "}" for b in blocks)


def render_output(value: Any, kind: str | None, collection: str | None) -> str | None:
    """Canonical text for a structured value returned by solve(); None when there is nothing to render."""
    obj = TYPES.get(collection or "")
    if obj is None or kind == "str":
        return None
    try:
        if obj == "binary_tree":
            return _tree(value)
        if obj == "decorated_permutation":
            if isinstance(value, list) and all(isinstance(x, int) or x in ("+", "-") for x in value):
                return "[" + ",".join(str(x) for x in value) + "]"
            return None
        if isinstance(value, str):  # repr of a top-level set of frozensets: only a set partition can be unordered
            if obj != "set_partition" or re.sub(r"frozenset|set|[0-9,\s{}()\[\]]", "", value):
                return None
            groups = re.findall(r"\{([0-9, ]*)\}", value.replace("frozenset()", "{}").replace("set()", "{}"))
            blocks = [sorted(int(x) for x in g.replace(" ", "").split(",") if x) for g in groups]
        elif isinstance(value, list):
            blocks = [_block(item) for item in value]
            if any(b is None for b in blocks):
                return None
        else:
            return None
        blocks = [b for b in blocks if b]
        if obj == "set_partition":
            blocks.sort(key=lambda b: b[0])
            return "{" + _braces(blocks) + "}"
        return "[" + _braces(blocks) + "]"
    except (ValueError, TypeError):
        return None
