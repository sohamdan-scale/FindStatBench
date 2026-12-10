"""Helpers for turning public examples into test cases."""

from __future__ import annotations

from typing import Any, Mapping


def public_test_cases(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return public examples in a test-case-like shape."""
    rows: list[dict[str, Any]] = []
    for example in bundle.get("public_examples", []):
        rows.append(
            {
                "input_object": example["input_object"],
                "output_int": example.get("output_int"),
                "output_object": example.get("output_object"),
                "output_raw": example["output_raw"],
            }
        )
    return rows

