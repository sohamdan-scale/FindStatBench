"""Expand task definitions into lean instance-level benchmark rows."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator, Mapping

from findstatbench.benchmark.build_tasks import split_visible_examples
from findstatbench.config import BuildSettings, PathConfig, default_paths
from findstatbench.utils.io import ensure_parent, iter_jsonl, read_jsonl


@dataclass(slots=True)
class _JsonlSink:
    """Atomic streaming JSONL writer."""

    destination: Path
    _handle: Any = field(init=False, repr=False)
    _temp_path: Path = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ensure_parent(self.destination)
        self._handle = NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=self.destination.parent)
        self._temp_path = Path(self._handle.name)

    def write(self, row: Mapping[str, Any]) -> None:
        self._handle.write(json.dumps(dict(row), sort_keys=True, ensure_ascii=False))
        self._handle.write("\n")

    def close(self) -> None:
        self._handle.close()
        self._temp_path.replace(self.destination)


def _task_bundle_lookup(paths: PathConfig) -> dict[str, Mapping[str, Any]]:
    return {row["task_id"]: row for row in read_jsonl(paths.task_bundles_path)}


def _iter_source_rows(path_config: PathConfig) -> Iterator[tuple[str, Mapping[str, Any]]]:
    for row in iter_jsonl(path_config.parsed_statistics_path):
        yield "statistic", row
    for row in iter_jsonl(path_config.parsed_maps_path):
        yield "map", row


def _source_id(task_type: str, row: Mapping[str, Any]) -> str:
    return str(row["statistic_id"] if task_type == "statistic" else row["map_id"])


def build_instance_artifacts(
    paths: PathConfig | None = None,
    settings: BuildSettings | None = None,
) -> dict[str, Any]:
    """Build scalable instance exports from parsed task sources."""
    path_config = paths or default_paths()
    build_settings = settings or BuildSettings()
    task_lookup = _task_bundle_lookup(path_config)

    public_sink = _JsonlSink(path_config.instance_prompts_public_path)
    hidden_sink = _JsonlSink(path_config.instance_prompts_hidden_path)
    direct_sink = _JsonlSink(path_config.direct_answer_instances_path)

    total_hidden = 0
    total_direct = 0

    try:
        for task_type, row in _iter_source_rows(path_config):
            source_id = _source_id(task_type, row)
            task_id = f"{task_type}::{source_id}"
            bundle = task_lookup.get(task_id)
            if bundle is None:
                continue

            public_examples, heldout_examples = split_visible_examples(
                row["image_pairs"],
                build_settings.seed,
                task_id,
                build_settings.public_fraction,
                build_settings.max_public_examples,
            )
            metadata = {
                "collection_name": bundle["metadata"].get("collection_name"),
                "codomain_name": bundle["metadata"].get("codomain_name"),
                "created": bundle["metadata"].get("created"),
            }
            for index, example in enumerate(heldout_examples):
                instance_id = f"{task_id}::inst::{index:06d}"
                base_row = {
                    "instance_id": instance_id,
                    "task_id": task_id,
                    "task_type": task_type,
                    "source_id": source_id,
                    "task_prompt_ref": task_id,
                    "metadata": metadata,
                }
                public_sink.write(base_row)
                hidden_sink.write(
                    {
                        **base_row,
                        "evaluation_input": example["input_object"],
                        "gold_output_raw": example["output_raw"],
                        "gold_output_int": example.get("output_int"),
                        "gold_output_object": example.get("output_object"),
                    }
                )
                total_hidden += 1
                if build_settings.include_direct_answer_instances:
                    direct_sink.write(
                        {
                            "instance_id": instance_id,
                            "task_id": task_id,
                            "task_type": task_type,
                            "source_id": source_id,
                            "task_prompt_ref": task_id,
                            "input_object": example["input_object"],
                            "question": (
                                f"Using task {task_id}, what is the answer for obj = "
                                f"{example['input_object']['normalized']}? Return only the integer."
                                if task_type == "statistic"
                                else f"Using task {task_id}, what is the image of obj = "
                                f"{example['input_object']['normalized']}? Return only the canonical output object."
                            ),
                            "gold_answer": example["output_raw"] if task_type == "map" else example["output_int"],
                            "metadata": metadata,
                        }
                    )
                    total_direct += 1
    finally:
        public_sink.close()
        hidden_sink.close()
        direct_sink.close()

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": {
            "total_instance_prompts": total_hidden,
            "total_direct_answer_instances": total_direct,
        },
    }
