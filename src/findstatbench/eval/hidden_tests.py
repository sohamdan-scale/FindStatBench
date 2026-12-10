"""Helpers for hidden evaluation cases."""

from __future__ import annotations

from typing import Any, Mapping


def hidden_test_cases(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return hidden split rows as evaluator cases."""
    return [dict(row) for row in rows]

