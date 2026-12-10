"""Helpers for statistic task construction."""

from __future__ import annotations

from typing import Any, Mapping

from findstatbench.benchmark.prompt_templates import render_statistic_prompt


def build_statistic_task(
    statistic: Mapping[str, Any],
    collection: Mapping[str, Any] | None,
    public_examples: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a task-level prompt record for a statistic."""
    task_id = f"statistic::{statistic['statistic_id']}"
    prompt = render_statistic_prompt(statistic, collection, public_examples)
    return {
        "task_id": task_id,
        "task_type": "statistic",
        "source_id": statistic["statistic_id"],
        "prompt": prompt,
        "expected_signature": "def solve(obj): -> int",
        "collection_metadata": {
            "collection": collection or statistic["collection"],
        },
        "metadata": {
            "title": statistic["title"],
            "description_first_line": statistic["description_first_line"],
            "full_description": statistic["full_description"],
            "references": statistic.get("references", []),
            "created": statistic.get("created"),
            "updated": statistic.get("updated"),
            "related_links": statistic.get("related_links", []),
            "parse_warnings": statistic.get("parse_warnings", []),
            "source_path": statistic.get("source_path"),
        },
        "visible_image_pairs_count": len(statistic.get("image_pairs", [])),
    }
