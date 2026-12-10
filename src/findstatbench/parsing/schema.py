"""Core schema objects used across crawl, parse, build, and eval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class LinkRef:
    """A labeled link discovered on FindStat."""

    label: str
    url: str


@dataclass(slots=True)
class CollectionRef:
    """A reference to a FindStat combinatorial collection."""

    name: str
    url: str
    collection_id: str | None = None
    slug: str | None = None


@dataclass(slots=True)
class CatalogEntry:
    """A collection/statistic/map catalog entry discovered during crawling."""

    identifier: str
    url: str
    domain: str | None = None
    codomain: str | None = None
    name: str | None = None
    properties: str | None = None
    source_asset: str | None = None


@dataclass(slots=True)
class CrawlRecord:
    """Metadata for one fetched resource."""

    url: str
    local_path: str
    kind: str
    status_code: int
    fetched_at: str
    sha256: str
    content_type: str | None
    from_cache: bool
    bytes_written: int


@dataclass(slots=True)
class CanonicalObjectPayload:
    """JSON-serializable object canonicalization payload."""

    raw: str
    normalized: str
    parsed: Any | None
    parsed_kind: str | None
    collection_hint: str | None
    size_hint: int | None
    robustness_variants: list[str]
    warnings: list[str]


@dataclass(slots=True)
class ImagePair:
    """A visible object/value or object/object example from FindStat."""

    input_object: CanonicalObjectPayload
    output_raw: str
    output_int: int | None = None
    output_object: CanonicalObjectPayload | None = None
    size_hint: int | None = None


@dataclass(slots=True)
class CollectionRecord:
    """Parsed collection metadata."""

    collection_id: str | None
    slug: str
    display_name: str
    url: str
    definition: str
    example_objects: list[str]
    encoding_details: list[str]
    enumerative_info: list[str]
    browse_links: list[LinkRef]
    canonicalization_notes: list[str]
    section_text: dict[str, str]
    source_path: str
    parse_warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StatisticRecord:
    """Parsed statistic metadata."""

    statistic_id: str
    url: str
    title: str
    description_first_line: str
    full_description: str
    collection: CollectionRef
    references: list[str]
    code_snippet: str | None
    created: str | None
    updated: str | None
    image_pairs: list[ImagePair]
    related_links: list[LinkRef]
    example_values: list[int]
    contributor_metadata: dict[str, str | None]
    source_path: str
    parse_warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class MapRecord:
    """Parsed map metadata."""

    map_id: str
    url: str
    title: str
    full_description: str
    domain: CollectionRef
    codomain: CollectionRef
    references: list[str]
    code_snippet: str | None
    properties: list[str]
    weight: str | None
    created: str | None
    updated: str | None
    image_pairs: list[ImagePair]
    related_links: list[LinkRef]
    source_path: str
    parse_warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TaskPromptRecord:
    """A task-level benchmark prompt."""

    task_id: str
    task_type: str
    source_id: str
    prompt: str
    expected_signature: str
    collection_metadata: dict[str, Any]
    metadata: dict[str, Any]
    visible_image_pairs_count: int


@dataclass(slots=True)
class TaskBundleRecord:
    """A task with visible public and hidden examples."""

    task_id: str
    task_type: str
    source_id: str
    prompt: str
    expected_signature: str
    public_examples: list[ImagePair]
    heldout_examples: list[ImagePair]
    metadata: dict[str, Any]


@dataclass(slots=True)
class InstancePromptRecord:
    """An instance-level prompt and evaluation record."""

    instance_id: str
    task_id: str
    task_type: str
    source_id: str
    split_family: str
    prompt: str
    public_examples: list[ImagePair]
    evaluation_input: CanonicalObjectPayload
    gold_output_raw: str
    gold_output_int: int | None
    gold_output_object: CanonicalObjectPayload | None
    metadata: dict[str, Any]


@dataclass(slots=True)
class AstWarning:
    """A warning emitted by static AST checks."""

    code: str
    message: str


@dataclass(slots=True)
class EvalInstanceResult:
    """Per-instance evaluation output."""

    instance_id: str
    task_id: str
    task_type: str
    passed: bool
    predicted_raw: str | None
    predicted_canonical: str | None
    expected_raw: str
    expected_canonical: str
    error: str | None

