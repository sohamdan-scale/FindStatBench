"""Configuration helpers for FindStatBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def package_root() -> Path:
    """Return the repository root from the installed source layout."""
    return Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class CrawlSettings:
    """HTTP crawling settings."""

    base_url: str = "https://www.findstat.org"
    user_agent: str = "findstatbench/0.1 (+https://www.findstat.org/)"
    timeout_seconds: float = 30.0
    min_delay_seconds: float = 1.0
    max_retries: int = 4
    backoff_base_seconds: float = 1.5
    force: bool = False


@dataclass(slots=True)
class BuildSettings:
    """Benchmark-building settings."""

    seed: int = 20260329
    min_visible_pairs: int = 4
    public_fraction: float = 0.3
    max_public_examples: int = 5
    temporal_split_enabled: bool = True
    include_direct_answer_instances: bool = False


@dataclass(slots=True)
class EvalSettings:
    """Evaluator settings."""

    timeout_seconds: float = 2.0  # unused by the sandbox; kept for older configs
    memory_limit_mb: int = 256
    per_instance_seconds: float = 2.0  # CPU seconds per instance
    task_overhead_seconds: float = 60.0  # task CPU cap = per_instance_seconds x instances + this
    python_executable: str = "python"


@dataclass(slots=True)
class PathConfig:
    """Filesystem layout for the repository."""

    root: Path = field(default_factory=package_root)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def benchmark_dir(self) -> Path:
        return self.data_dir / "benchmark"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def raw_collections_dir(self) -> Path:
        return self.raw_dir / "collections"

    @property
    def raw_statistics_dir(self) -> Path:
        return self.raw_dir / "statistics"

    @property
    def raw_maps_dir(self) -> Path:
        return self.raw_dir / "maps"

    @property
    def raw_catalogs_dir(self) -> Path:
        return self.raw_dir / "catalogs"

    @property
    def crawl_manifest_path(self) -> Path:
        return self.raw_dir / "crawl_manifest.json"

    @property
    def parsed_collections_path(self) -> Path:
        return self.parsed_dir / "collections.jsonl"

    @property
    def parsed_statistics_path(self) -> Path:
        return self.parsed_dir / "statistics.jsonl"

    @property
    def parsed_maps_path(self) -> Path:
        return self.parsed_dir / "maps.jsonl"

    @property
    def parse_manifest_path(self) -> Path:
        return self.parsed_dir / "parse_manifest.json"

    @property
    def tasks_path(self) -> Path:
        return self.benchmark_dir / "task_prompts.jsonl"

    @property
    def closed_book_tasks_path(self) -> Path:
        return self.benchmark_dir / "closed_book_task_prompts.jsonl"

    @property
    def task_bundles_path(self) -> Path:
        return self.benchmark_dir / "task_bundles.jsonl"

    @property
    def instance_prompts_public_path(self) -> Path:
        return self.benchmark_dir / "instance_prompts_public.jsonl"

    @property
    def instance_prompts_hidden_path(self) -> Path:
        return self.benchmark_dir / "instance_prompts_hidden.jsonl"

    @property
    def direct_answer_instances_path(self) -> Path:
        return self.benchmark_dir / "direct_answer_instances.jsonl"

    @property
    def splits_dir(self) -> Path:
        return self.benchmark_dir / "splits"

    @property
    def build_manifest_path(self) -> Path:
        return self.benchmark_dir / "build_manifest.json"

    @property
    def counts_json_path(self) -> Path:
        return self.reports_dir / "counts.json"

    @property
    def counts_markdown_path(self) -> Path:
        return self.reports_dir / "counts.md"

    @property
    def manifest_report_json_path(self) -> Path:
        return self.reports_dir / "manifest_report.json"

    @property
    def manifest_report_markdown_path(self) -> Path:
        return self.reports_dir / "manifest_report.md"


def default_paths() -> PathConfig:
    """Return the default repository paths."""
    return PathConfig()
