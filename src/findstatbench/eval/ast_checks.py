"""Lightweight AST checks for suspicious submissions."""

from __future__ import annotations

import ast
from collections import Counter
from typing import Any, Iterable

from findstatbench.parsing.schema import AstWarning


DISALLOWED_IMPORT_ROOTS = {
    "builtins",
    "importlib",
    "inspect",
    "io",
    "os",
    "pathlib",
    "pickle",
    "requests",
    "shutil",
    "socket",
    "subprocess",
    "sys",
    "urllib",
}


def _public_strings(public_examples: Iterable[dict[str, Any]]) -> set[str]:
    values: set[str] = set()
    for example in public_examples:
        raw = example.get("input_object", {}).get("normalized")
        if raw:
            values.add(str(raw))
    return values


def run_ast_checks(code: str, public_examples: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """Analyze submission code and emit suspiciousness warnings."""
    warnings: list[AstWarning] = []
    suspicious = False
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "syntax_error": f"{exc.msg} at line {exc.lineno}:{exc.offset}",
            "warnings": [],
            "suspicious": True,
        }

    public_example_strings = _public_strings(public_examples)
    literal_counter: Counter[str] = Counter()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in DISALLOWED_IMPORT_ROOTS:
                    warnings.append(AstWarning("disallowed_import", f"Imports `{alias.name}` which is disallowed."))
                    suspicious = True
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if root in DISALLOWED_IMPORT_ROOTS:
                warnings.append(AstWarning("disallowed_import", f"Imports from `{module}` which is disallowed."))
                suspicious = True
        elif isinstance(node, (ast.List, ast.Set, ast.Tuple)) and len(node.elts) >= 100:
            warnings.append(
                AstWarning(
                    "large_literal",
                    f"Contains a large literal with {len(node.elts)} elements.",
                )
            )
            suspicious = True
        elif isinstance(node, ast.Dict) and len(node.keys) >= 100:
            warnings.append(AstWarning("large_literal", f"Contains a large dict literal with {len(node.keys)} entries."))
            suspicious = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            literal_counter[node.value] += 1
            if node.value in public_example_strings:
                warnings.append(
                    AstWarning(
                        "example_string_literal",
                        "Contains an exact public-example object string literal.",
                    )
                )
        elif isinstance(node, ast.Compare):
            for comparator in node.comparators:
                if isinstance(comparator, ast.Constant) and isinstance(comparator.value, str):
                    if comparator.value in public_example_strings:
                        warnings.append(
                            AstWarning(
                                "branch_on_example",
                                "Branches on a string matching a public example input.",
                            )
                        )
                        suspicious = True

    repeated_literals = {literal: count for literal, count in literal_counter.items() if count >= 5}
    if repeated_literals:
        warnings.append(
            AstWarning(
                "repeated_string_literals",
                f"Repeated string literals detected: {sorted(repeated_literals)[:5]}",
            )
        )

    return {
        "syntax_error": None,
        "warnings": [{"code": warning.code, "message": warning.message} for warning in warnings],
        "suspicious": suspicious,
    }

