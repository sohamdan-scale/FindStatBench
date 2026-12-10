"""Command-line interface for FindStatBench."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from findstatbench.benchmark.build_instances import build_instance_artifacts
from findstatbench.benchmark.build_splits import build_splits
from findstatbench.benchmark.build_tasks import build_task_artifacts
from findstatbench.config import BuildSettings, CrawlSettings, EvalSettings, PathConfig, default_paths
from findstatbench.eval.runner import evaluate_submission
from findstatbench.parsing.parse_collections import parse_collection_files
from findstatbench.parsing.parse_maps import parse_map_files
from findstatbench.parsing.parse_statistics import parse_statistic_files
from findstatbench.scraping.crawl_all import crawl_all
from findstatbench.utils.io import ensure_dir, read_json, read_jsonl, write_json
from findstatbench.utils.logging_utils import setup_logging


LOGGER = logging.getLogger(__name__)


def run_parse_pipeline(paths: PathConfig | None = None) -> dict[str, Any]:
    """Parse all raw artifacts into JSONL files."""
    path_config = paths or default_paths()
    collections = parse_collection_files(path_config)
    statistics = parse_statistic_files(path_config)
    maps = parse_map_files(path_config)

    crawl_manifest = read_json(path_config.crawl_manifest_path) if path_config.crawl_manifest_path.exists() else {}
    discovered_counts = crawl_manifest.get("counts", {})

    manifest = {
        "parsable_collections_count": collections["count"],
        "parsable_statistics_count": statistics["count"],
        "parsable_maps_count": maps["count"],
        "total_statistic_image_pairs": statistics["image_pairs"],
        "total_map_image_pairs": maps["image_pairs"],
        "parse_failures": {
            "collections": max(0, int(discovered_counts.get("discovered_collections_count", collections["count"])) - collections["count"]),
            "statistics": max(0, int(discovered_counts.get("discovered_statistics_count", statistics["count"])) - statistics["count"]),
            "maps": max(0, int(discovered_counts.get("discovered_maps_count", maps["count"])) - maps["count"]),
        },
    }
    write_json(path_config.parse_manifest_path, manifest)
    return manifest


def run_build_pipeline(paths: PathConfig | None = None, settings: BuildSettings | None = None) -> dict[str, Any]:
    """Build task prompts, instance prompts, and split files."""
    path_config = paths or default_paths()
    build_settings = settings or BuildSettings()
    task_summary = build_task_artifacts(path_config, build_settings)
    instance_summary = build_instance_artifacts(path_config, build_settings)
    split_summary = build_splits(path_config, build_settings)
    summary = {
        "task_summary": task_summary,
        "instance_summary": instance_summary,
        "split_summary": split_summary,
    }
    build_manifest = read_json(path_config.build_manifest_path) if path_config.build_manifest_path.exists() else {}
    build_manifest["instance_counts"] = instance_summary["counts"]
    build_manifest["split_counts"] = split_summary["counts_by_split"]
    write_json(path_config.build_manifest_path, build_manifest)
    return summary


def _prompt_previews(task_prompts: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    previews: list[dict[str, Any]] = []
    for row in task_prompts[:limit]:
        previews.append(
            {
                "task_id": row["task_id"],
                "task_type": row["task_type"],
                "prompt_preview": row["prompt"][:400],
            }
        )
    return previews


def _counts_markdown(report: dict[str, Any]) -> str:
    counts = report["counts"]
    lines = [
        "# FindStatBench Counts",
        "",
        f"- raw_statistics_count: {counts['raw_statistics_count']}",
        f"- raw_maps_count: {counts['raw_maps_count']}",
        f"- raw_collections_count: {counts['raw_collections_count']}",
        f"- parsable_statistics_count: {counts['parsable_statistics_count']}",
        f"- parsable_maps_count: {counts['parsable_maps_count']}",
        f"- total_statistic_image_pairs: {counts['total_statistic_image_pairs']}",
        f"- total_map_image_pairs: {counts['total_map_image_pairs']}",
        f"- total_task_prompts: {counts['total_task_prompts']}",
        f"- total_instance_prompts: {counts['total_instance_prompts']}",
        "",
        "## Counts By Task Type",
    ]
    for key, value in counts["counts_by_task_type"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Counts By Collection"])
    for key, value in counts["counts_by_collection"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Counts By Split"])
    for key, value in counts["counts_by_split"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def _manifest_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# FindStatBench Manifest Report",
        "",
        "## Parse Failures",
    ]
    for key, value in report["parse_failures"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Dropped Tasks"])
    for key, value in report["tasks_dropped_by_filters"].items():
        lines.append(f"- {key}: {value}")
    visible = report["visible_image_pair_stats"]
    lines.extend(
        [
            "",
            "## Visible Image Pair Statistics",
            f"- min: {visible['min']}",
            f"- median: {visible['median']}",
            f"- max: {visible['max']}",
            "",
            "## Prompt Examples",
        ]
    )
    for preview in report["prompt_examples"]:
        lines.append(f"- {preview['task_id']}: {preview['prompt_preview']!r}")
    return "\n".join(lines) + "\n"


def run_report_pipeline(paths: PathConfig | None = None) -> dict[str, Any]:
    """Compute and write counts/report artifacts."""
    path_config = paths or default_paths()
    ensure_dir(path_config.reports_dir)

    crawl_manifest = read_json(path_config.crawl_manifest_path) if path_config.crawl_manifest_path.exists() else {}
    parse_manifest = read_json(path_config.parse_manifest_path) if path_config.parse_manifest_path.exists() else {}
    build_manifest = read_json(path_config.build_manifest_path) if path_config.build_manifest_path.exists() else {}
    split_manifest_path = path_config.splits_dir / "split_manifest.json"
    split_manifest = read_json(split_manifest_path) if split_manifest_path.exists() else {}

    task_prompts = read_jsonl(path_config.tasks_path)
    statistics = [] if parse_manifest else read_jsonl(path_config.parsed_statistics_path)
    maps = [] if parse_manifest else read_jsonl(path_config.parsed_maps_path)

    crawl_counts = crawl_manifest.get("counts", {})
    counts = {
        "raw_statistics_count": crawl_counts.get("raw_statistics_count")
        or crawl_counts.get("discovered_statistics_count")
        or len(statistics),
        "raw_maps_count": crawl_counts.get("raw_maps_count") or crawl_counts.get("discovered_maps_count") or len(maps),
        "raw_collections_count": crawl_counts.get("raw_collections_count")
        or crawl_counts.get("discovered_collections_count")
        or len(read_jsonl(path_config.parsed_collections_path)),
        "parsable_statistics_count": parse_manifest.get("parsable_statistics_count", len(statistics)),
        "parsable_maps_count": parse_manifest.get("parsable_maps_count", len(maps)),
        "total_statistic_image_pairs": parse_manifest.get(
            "total_statistic_image_pairs",
            sum(len(row.get("image_pairs", [])) for row in statistics),
        ),
        "total_map_image_pairs": parse_manifest.get(
            "total_map_image_pairs",
            sum(len(row.get("image_pairs", [])) for row in maps),
        ),
        "total_task_prompts": build_manifest.get("counts", {}).get("total_task_prompts", len(task_prompts)),
        "total_instance_prompts": build_manifest.get("instance_counts", {}).get("total_instance_prompts", 0),
        "counts_by_collection": build_manifest.get("counts", {}).get("counts_by_collection", {}),
        "counts_by_task_type": build_manifest.get("counts", {}).get("counts_by_task_type", {}),
        "counts_by_split": split_manifest.get("counts_by_split", {}),
    }

    manifest_report = {
        "counts": counts,
        "parse_failures": parse_manifest.get("parse_failures", {}),
        "tasks_dropped_by_filters": build_manifest.get("drop_reasons", {}),
        "visible_image_pair_stats": {
            "min": build_manifest.get("counts", {}).get("visible_image_pairs_min", 0),
            "median": build_manifest.get("counts", {}).get("visible_image_pairs_median", 0),
            "max": build_manifest.get("counts", {}).get("visible_image_pairs_max", 0),
        },
        "prompt_examples": _prompt_previews(task_prompts),
    }

    write_json(path_config.counts_json_path, counts)
    path_config.counts_markdown_path.write_text(_counts_markdown({"counts": counts}), encoding="utf-8")
    write_json(path_config.manifest_report_json_path, manifest_report)
    path_config.manifest_report_markdown_path.write_text(_manifest_markdown(manifest_report), encoding="utf-8")
    return manifest_report



def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argparse parser."""
    parser = argparse.ArgumentParser(prog="findstatbench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    crawl_parser = subparsers.add_parser("crawl", help="crawl raw FindStat HTML and static catalogs")
    crawl_parser.add_argument("--force", action="store_true", help="re-fetch pages even if cached")
    crawl_parser.add_argument("--delay", type=float, default=1.0, help="minimum delay between requests")
    crawl_parser.add_argument("--timeout", type=float, default=30.0, help="request timeout in seconds")
    crawl_parser.add_argument("--max-retries", type=int, default=4, help="maximum HTTP retries")

    subparsers.add_parser("parse", help="parse raw HTML into structured JSONL artifacts")

    build_parser_cmd = subparsers.add_parser("build", help="build prompts, instances, and splits")
    build_parser_cmd.add_argument("--seed", type=int, default=20260329)
    build_parser_cmd.add_argument("--min-visible-pairs", type=int, default=4)
    build_parser_cmd.add_argument("--public-fraction", type=float, default=0.3)
    build_parser_cmd.add_argument("--max-public-examples", type=int, default=5)
    build_parser_cmd.add_argument("--include-direct-answer", action="store_true")

    subparsers.add_parser("report", help="generate count and manifest reports")

    eval_parser = subparsers.add_parser("eval", help="evaluate generated Python code")
    eval_parser.add_argument("--submission", required=True, help="submission file path or raw code string")
    eval_parser.add_argument("--split", required=True, help="hidden split JSONL to evaluate against")
    eval_parser.add_argument("--timeout", type=float, default=2.0)
    eval_parser.add_argument("--memory-limit-mb", type=int, default=256)
    eval_parser.add_argument("--python-executable", default=sys.executable)
    eval_parser.add_argument("--output", help="optional path for JSON evaluation results")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = default_paths()

    if args.command == "crawl":
        result = crawl_all(
            paths,
            CrawlSettings(
                force=args.force,
                min_delay_seconds=args.delay,
                timeout_seconds=args.timeout,
                max_retries=args.max_retries,
            ),
        )
        print(json.dumps(result["counts"], indent=2, sort_keys=True))
        return 0

    if args.command == "parse":
        result = run_parse_pipeline(paths)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "build":
        result = run_build_pipeline(
            paths,
            BuildSettings(
                seed=args.seed,
                min_visible_pairs=args.min_visible_pairs,
                public_fraction=args.public_fraction,
                max_public_examples=args.max_public_examples,
                include_direct_answer_instances=args.include_direct_answer,
            ),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "report":
        result = run_report_pipeline(paths)
        print(json.dumps(result["counts"], indent=2, sort_keys=True))
        return 0

    if args.command == "eval":
        result = evaluate_submission(
            submission=args.submission,
            split_path=args.split,
            settings=EvalSettings(
                timeout_seconds=args.timeout,
                memory_limit_mb=args.memory_limit_mb,
                python_executable=args.python_executable,
            ),
        )
        if args.output:
            output_path = Path(args.output)
            write_json(output_path, result)
            LOGGER.info("Wrote evaluation results to %s", output_path)
        print(json.dumps(result["aggregate"], indent=2, sort_keys=True))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
