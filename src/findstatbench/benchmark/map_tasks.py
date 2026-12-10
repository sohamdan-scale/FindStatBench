"""Helpers for map task construction."""

from __future__ import annotations

from typing import Any, Mapping

from findstatbench.benchmark.prompt_templates import render_map_prompt


def build_map_task(
    mapping_record: Mapping[str, Any],
    domain_collection: Mapping[str, Any] | None,
    codomain_collection: Mapping[str, Any] | None,
    public_examples: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a task-level prompt record for a map."""
    task_id = f"map::{mapping_record['map_id']}"
    prompt = render_map_prompt(mapping_record, domain_collection, codomain_collection, public_examples)
    return {
        "task_id": task_id,
        "task_type": "map",
        "source_id": mapping_record["map_id"],
        "prompt": prompt,
        "expected_signature": "def solve(obj): -> object",
        "collection_metadata": {
            "domain": domain_collection or mapping_record["domain"],
            "codomain": codomain_collection or mapping_record["codomain"],
        },
        "metadata": {
            "title": mapping_record["title"],
            "full_description": mapping_record.get("full_description"),
            "properties": mapping_record.get("properties", []),
            "created": mapping_record.get("created"),
            "updated": mapping_record.get("updated"),
            "related_links": mapping_record.get("related_links", []),
            "parse_warnings": mapping_record.get("parse_warnings", []),
            "source_path": mapping_record.get("source_path"),
        },
        "visible_image_pairs_count": len(mapping_record.get("image_pairs", [])),
    }
