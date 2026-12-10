"""Build task prompts and task bundles from parsed artifacts."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import UTC, datetime
from statistics import median
from typing import Any, Mapping

from findstatbench.benchmark.filters import summarize_drop_reasons, task_drop_reasons
from findstatbench.benchmark.map_tasks import build_map_task
from findstatbench.benchmark.stats_tasks import build_statistic_task
from findstatbench.benchmark.prompt_templates import (
    render_closed_book_map_prompt,
    render_closed_book_statistic_prompt,
)
from findstatbench.config import BuildSettings, PathConfig, default_paths
from findstatbench.utils.hashing import short_hash
from findstatbench.utils.io import iter_jsonl, read_json, read_jsonl, write_json, write_jsonl


def _collection_lookup(collections: list[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    lookup: dict[str, Mapping[str, Any]] = {}
    for collection in collections:
        display = str(collection.get("display_name", "")).strip().lower()
        slug = str(collection.get("slug", "")).strip().lower()
        if display:
            lookup[display] = collection
        if slug:
            lookup[slug] = collection
    return lookup


def _lookup_collection(lookup: Mapping[str, Mapping[str, Any]], name_or_slug: str | None) -> Mapping[str, Any] | None:
    if not name_or_slug:
        return None
    return lookup.get(name_or_slug.strip().lower())


def _example_sort_key(example: Mapping[str, Any], salt: str) -> tuple[int, str]:
    size_hint = example.get("size_hint")
    if size_hint is None:
        size_hint = example.get("input_object", {}).get("size_hint")
    if size_hint is None:
        size_hint = 1_000_000
    normalized = example.get("input_object", {}).get("normalized", "")
    return (int(size_hint), short_hash([salt, normalized]))


def split_visible_examples(
    examples: list[Mapping[str, Any]],
    seed: int,
    task_id: str,
    public_fraction: float,
    max_public_examples: int,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split visible examples into public and heldout sets deterministically."""
    if len(examples) <= 1:
        return [], list(examples)

    sorted_examples = sorted(examples, key=lambda example: _example_sort_key(example, f"{seed}:{task_id}"))
    public_count = round(len(sorted_examples) * public_fraction)
    public_count = max(1, public_count)
    public_count = min(public_count, max_public_examples, len(sorted_examples) - 1)

    raw_positions = [round(((index + 0.5) * len(sorted_examples) / public_count) - 0.5) for index in range(public_count)]
    chosen_indices = []
    seen_indices: set[int] = set()
    for position in raw_positions:
        position = max(0, min(len(sorted_examples) - 1, position))
        while position in seen_indices and position + 1 < len(sorted_examples):
            position += 1
        while position in seen_indices and position - 1 >= 0:
            position -= 1
        if position not in seen_indices:
            chosen_indices.append(position)
            seen_indices.add(position)

    public_examples = [example for index, example in enumerate(sorted_examples) if index in seen_indices]
    heldout_examples = [example for index, example in enumerate(sorted_examples) if index not in seen_indices]
    if not heldout_examples and public_examples:
        heldout_examples = [public_examples.pop()]
    return public_examples, heldout_examples


def _task_bundle(
    task_record: Mapping[str, Any],
    public_examples: list[Mapping[str, Any]],
    extra_metadata: Mapping[str, Any],
    heldout_examples_count: int,
) -> dict[str, Any]:
    return {
        "task_id": task_record["task_id"],
        "task_type": task_record["task_type"],
        "source_id": task_record["source_id"],
        "prompt": task_record["prompt"],
        "expected_signature": task_record["expected_signature"],
        "public_examples": public_examples,
        "heldout_examples_count": heldout_examples_count,
        "metadata": {
            **task_record["metadata"],
            **extra_metadata,
        },
    }


def build_task_artifacts(
    paths: PathConfig | None = None,
    settings: BuildSettings | None = None,
) -> dict[str, Any]:
    """Build task-level prompts and task bundles from parsed JSONL files."""
    path_config = paths or default_paths()
    build_settings = settings or BuildSettings()

    collections = read_jsonl(path_config.parsed_collections_path)
    collection_lookup = _collection_lookup(collections)

    task_prompts: list[dict[str, Any]] = []
    closed_book_task_prompts: list[dict[str, Any]] = []
    task_bundles: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    visible_pair_counts: list[int] = []
    counts_by_collection: dict[str, int] = defaultdict(int)
    counts_by_task_type: dict[str, int] = defaultdict(int)

    for statistic in iter_jsonl(path_config.parsed_statistics_path):
        reasons = task_drop_reasons(statistic, "statistic", build_settings.min_visible_pairs)
        if reasons:
            dropped.append({"task_type": "statistic", "source_id": statistic["statistic_id"], "reasons": reasons})
            continue
        collection = _lookup_collection(collection_lookup, statistic.get("collection", {}).get("name"))
        task_id = f"statistic::{statistic['statistic_id']}"
        public_examples, heldout_examples = split_visible_examples(
            statistic["image_pairs"],
            build_settings.seed,
            task_id,
            build_settings.public_fraction,
            build_settings.max_public_examples,
        )
        task_record = build_statistic_task(statistic, collection, public_examples)
        closed_book_task_record = deepcopy(task_record)
        closed_book_task_record["prompt"] = render_closed_book_statistic_prompt(statistic, collection, public_examples)
        closed_book_task_record["metadata"] = {
            **closed_book_task_record["metadata"],
            "prompt_mode": "closed_book",
        }
        bundle = _task_bundle(
            task_record,
            public_examples,
            {
                "collection_name": statistic["collection"]["name"],
                "created": statistic.get("created"),
                "updated": statistic.get("updated"),
            },
            len(heldout_examples),
        )
        task_prompts.append(task_record)
        closed_book_task_prompts.append(closed_book_task_record)
        task_bundles.append(bundle)
        visible_pair_counts.append(len(statistic["image_pairs"]))
        counts_by_collection[statistic["collection"]["name"]] += 1
        counts_by_task_type["statistic"] += 1

    for mapping_record in iter_jsonl(path_config.parsed_maps_path):
        reasons = task_drop_reasons(mapping_record, "map", build_settings.min_visible_pairs)
        if reasons:
            dropped.append({"task_type": "map", "source_id": mapping_record["map_id"], "reasons": reasons})
            continue
        domain_collection = _lookup_collection(collection_lookup, mapping_record.get("domain", {}).get("name"))
        codomain_collection = _lookup_collection(collection_lookup, mapping_record.get("codomain", {}).get("name"))
        task_id = f"map::{mapping_record['map_id']}"
        public_examples, heldout_examples = split_visible_examples(
            mapping_record["image_pairs"],
            build_settings.seed,
            task_id,
            build_settings.public_fraction,
            build_settings.max_public_examples,
        )
        task_record = build_map_task(mapping_record, domain_collection, codomain_collection, public_examples)
        closed_book_task_record = deepcopy(task_record)
        closed_book_task_record["prompt"] = render_closed_book_map_prompt(
            mapping_record,
            domain_collection,
            codomain_collection,
            public_examples,
        )
        closed_book_task_record["metadata"] = {
            **closed_book_task_record["metadata"],
            "prompt_mode": "closed_book",
        }
        bundle = _task_bundle(
            task_record,
            public_examples,
            {
                "collection_name": mapping_record["domain"]["name"],
                "codomain_name": mapping_record["codomain"]["name"],
                "created": mapping_record.get("created"),
                "updated": mapping_record.get("updated"),
            },
            len(heldout_examples),
        )
        task_prompts.append(task_record)
        closed_book_task_prompts.append(closed_book_task_record)
        task_bundles.append(bundle)
        visible_pair_counts.append(len(mapping_record["image_pairs"]))
        counts_by_collection[mapping_record["domain"]["name"]] += 1
        counts_by_task_type["map"] += 1

    write_jsonl(path_config.tasks_path, task_prompts)
    write_jsonl(path_config.closed_book_tasks_path, closed_book_task_prompts)
    write_jsonl(path_config.task_bundles_path, task_bundles)

    existing_summary = read_json(path_config.build_manifest_path) if path_config.build_manifest_path.exists() else {}
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": {
            "total_task_prompts": len(task_prompts),
            "total_closed_book_task_prompts": len(closed_book_task_prompts),
            "dropped_tasks": len(dropped),
            "counts_by_collection": dict(sorted(counts_by_collection.items())),
            "counts_by_task_type": dict(sorted(counts_by_task_type.items())),
            "visible_image_pairs_min": min(visible_pair_counts) if visible_pair_counts else 0,
            "visible_image_pairs_median": median(visible_pair_counts) if visible_pair_counts else 0,
            "visible_image_pairs_max": max(visible_pair_counts) if visible_pair_counts else 0,
        },
        "dropped": dropped,
        "drop_reasons": summarize_drop_reasons(dropped),
        "prompt_examples": task_prompts[:3],
    }
    if "instance_counts" in existing_summary:
        summary["instance_counts"] = existing_summary["instance_counts"]
    if "split_counts" in existing_summary:
        summary["split_counts"] = existing_summary["split_counts"]
    write_json(path_config.build_manifest_path, summary)
    return summary
