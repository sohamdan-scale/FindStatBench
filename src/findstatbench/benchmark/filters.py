"""Eligibility filters for benchmark construction."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping


def task_drop_reasons(record: Mapping[str, Any], task_type: str, min_visible_pairs: int) -> list[str]:
    """Return the reasons a source record should be excluded."""
    reasons: list[str] = []
    image_pairs = record.get("image_pairs", [])
    if len(image_pairs) < min_visible_pairs:
        reasons.append("too_few_visible_pairs")
    if task_type == "statistic" and not (record.get("full_description") or record.get("description_first_line")):
        reasons.append("missing_description")
    if task_type == "map" and not record.get("full_description"):
        reasons.append("missing_description")
    if task_type == "map" and not record.get("codomain", {}).get("name"):
        reasons.append("missing_codomain")
    if task_type == "statistic":
        if not all(example.get("output_int") is not None for example in image_pairs):
            reasons.append("non_integer_example")
    else:
        if not all(example.get("output_object") is not None for example in image_pairs):
            reasons.append("non_object_example")
    return reasons


def summarize_drop_reasons(dropped: list[dict[str, Any]]) -> dict[str, int]:
    """Summarize drop reasons across source records."""
    counter: Counter[str] = Counter()
    for row in dropped:
        for reason in row["reasons"]:
            counter[reason] += 1
    return dict(counter)

