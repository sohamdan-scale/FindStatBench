"""Deterministic split generation for FindStatBench."""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any, Mapping

from findstatbench.config import BuildSettings, PathConfig, default_paths
from findstatbench.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl


def _partition(values: list[str], train_ratio: float = 0.7, valid_ratio: float = 0.15) -> dict[str, set[str]]:
    train_cut = round(len(values) * train_ratio)
    valid_cut = train_cut + round(len(values) * valid_ratio)
    return {
        "train": set(values[:train_cut]),
        "validation": set(values[train_cut:valid_cut]),
        "test": set(values[valid_cut:]),
    }


def _parse_sortable_date(value: str | None) -> tuple[int, str]:
    if not value:
        return (1, "")
    try:
        parsed = datetime.strptime(value.split(" by ", 1)[0], "%b %d, %Y at %H:%M")
        return (0, parsed.isoformat())
    except ValueError:
        return (0, value)


def _task_bundle_lookup(paths: PathConfig) -> dict[str, Mapping[str, Any]]:
    return {row["task_id"]: row for row in read_jsonl(paths.task_bundles_path)}


def _task_split_assignments(
    task_lookup: Mapping[str, Mapping[str, Any]],
    build_settings: BuildSettings,
) -> dict[str, set[str]]:
    rng = random.Random(build_settings.seed)
    task_ids = sorted(task_lookup)
    assignments: dict[str, set[str]] = defaultdict(set)

    iid_task_ids = task_ids[:]
    rng.shuffle(iid_task_ids)
    for split_name, task_id_set in _partition(iid_task_ids).items():
        file_name = f"iid_{split_name}"
        for task_id in task_id_set:
            assignments[task_id].add(file_name)

    collection_groups: dict[str, list[str]] = defaultdict(list)
    for task_id, bundle in task_lookup.items():
        collection_groups[bundle["metadata"].get("collection_name", "Unknown")].append(task_id)
    collection_keys = sorted(collection_groups)
    rng.shuffle(collection_keys)
    for split_name, collection_key_set in _partition(collection_keys).items():
        file_name = f"collection_{split_name}"
        for collection_key in collection_key_set:
            for task_id in collection_groups[collection_key]:
                assignments[task_id].add(file_name)

    for task_id, bundle in task_lookup.items():
        assignments[task_id].add("source_type_statistics" if bundle["task_type"] == "statistic" else "source_type_maps")

    temporal_task_ids = sorted(
        task_ids,
        key=lambda task_id: _parse_sortable_date(task_lookup[task_id]["metadata"].get("created")),
    )
    if build_settings.temporal_split_enabled and any(
        task_lookup[task_id]["metadata"].get("created") for task_id in temporal_task_ids
    ):
        for split_name, task_id_set in _partition(temporal_task_ids).items():
            file_name = f"temporal_{split_name}"
            for task_id in task_id_set:
                assignments[task_id].add(file_name)

    return assignments


def build_splits(paths: PathConfig | None = None, settings: BuildSettings | None = None) -> dict[str, Any]:
    """Build deterministic task-grouped split files."""
    path_config = paths or default_paths()
    build_settings = settings or BuildSettings()
    ensure_dir(path_config.splits_dir)

    task_lookup = _task_bundle_lookup(path_config)
    assignments = _task_split_assignments(task_lookup, build_settings)
    split_names = sorted({split_name for split_set in assignments.values() for split_name in split_set})
    counts_by_split = {name: 0 for name in split_names}
    rows_by_split = {name: [] for name in split_names}
    for task_id, bundle in sorted(task_lookup.items()):
        for split_name in assignments.get(task_id, set()):
            rows_by_split[split_name].append(
                {
                    "split_family": split_name,
                    "task_id": task_id,
                    "task_type": bundle["task_type"],
                    "source_id": bundle["source_id"],
                    "collection_name": bundle["metadata"].get("collection_name"),
                    "created": bundle["metadata"].get("created"),
                    "heldout_examples_count": bundle.get("heldout_examples_count", 0),
                }
            )
            counts_by_split[split_name] += int(bundle.get("heldout_examples_count", 0))
    for split_name, rows in rows_by_split.items():
        write_jsonl(path_config.splits_dir / f"{split_name}.jsonl", rows)

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "counts_by_split": dict(sorted(counts_by_split.items())),
    }
    write_json(path_config.splits_dir / "split_manifest.json", manifest)
    return manifest
