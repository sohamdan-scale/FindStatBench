"""Collection-aware object parsing and canonicalization."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any

from .text import collapse_whitespace


LIST_LIKE_RE = re.compile(r"^\s*[\[\(\{].*[\]\)\}]\s*$", re.DOTALL)
INTEGER_RE = re.compile(r"^[+-]?\d+$")
WORD_RE = re.compile(r"^[0-9A-Za-z_.-]+$")


def _normalize_string(value: str) -> str:
    return collapse_whitespace(value).replace(" ,", ",").replace("[ ", "[").replace(" ]", "]")


def _compact_list_string(value: str) -> str:
    return re.sub(r"\s+", "", value)


def _safe_literal_eval(text: str) -> Any | None:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


def _contains_set(value: Any) -> bool:
    if isinstance(value, set):
        return True
    if isinstance(value, list):
        return any(_contains_set(item) for item in value)
    if isinstance(value, tuple):
        return any(_contains_set(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_set(key) or _contains_set(item) for key, item in value.items())
    return False


def _parse_collection_specific(raw: str, collection_hint: str | None) -> tuple[Any | None, str | None]:
    normalized_hint = (collection_hint or "").lower()
    stripped = raw.strip()
    if not stripped:
        return "", "empty"
    if normalized_hint in {"binary words", "binary_words", "binarywords"}:
        return stripped.replace(" ", ""), "word"
    if normalized_hint in {"permutations", "integer partitions", "integer compositions", "parking functions"}:
        if LIST_LIKE_RE.match(stripped):
            parsed = _safe_literal_eval(stripped)
            if isinstance(parsed, (list, tuple)):
                return list(parsed), "sequence"
    if normalized_hint in {"finite cartan types", "finite_cartan_types"} and stripped.startswith("[") is False:
        return stripped.replace(" ", ""), "symbolic"
    return None, None


def canonicalize_python_value(value: Any, collection_hint: str | None = None) -> tuple[str, Any | None, str]:
    """Canonicalize a Python value into a stable string plus parsed form."""
    if isinstance(value, bool):
        return str(int(value)), int(value), "integer"
    if isinstance(value, int):
        return str(value), value, "integer"
    if isinstance(value, (list, tuple)):
        canonical = json.dumps(list(value), separators=(",", ":"), ensure_ascii=False)
        return canonical, list(value), "sequence"
    if isinstance(value, dict):
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return canonical, value, "mapping"
    if isinstance(value, str):
        canonicalized = canonicalize_object(value, collection_hint=collection_hint)
        return canonicalized.normalized, canonicalized.parsed, canonicalized.parsed_kind or "string"
    rendered = repr(value)
    normalized = _normalize_string(rendered)
    return normalized, None, "repr"


@dataclass(slots=True)
class CanonicalizedObject:
    """Normalized representation for a FindStat object encoding."""

    raw: str
    normalized: str
    parsed: Any | None
    parsed_kind: str | None
    collection_hint: str | None
    size_hint: int | None
    robustness_variants: list[str]
    warnings: list[str]


def size_hint_for_object(parsed: Any | None, normalized: str) -> int | None:
    """Infer an approximate size or level for stratification."""
    if isinstance(parsed, list):
        return len(parsed)
    if isinstance(parsed, tuple):
        return len(parsed)
    if isinstance(parsed, dict):
        return len(parsed)
    if isinstance(parsed, str):
        return len(parsed)
    if isinstance(parsed, int):
        return abs(parsed)
    if normalized:
        return len(normalized)
    return None


def canonicalize_object(raw: str, collection_hint: str | None = None) -> CanonicalizedObject:
    """Normalize and conservatively parse a FindStat object string."""
    warnings: list[str] = []
    raw_text = raw if raw is not None else ""
    normalized = _normalize_string(raw_text)

    parsed, parsed_kind = _parse_collection_specific(normalized, collection_hint)

    if parsed is None and INTEGER_RE.match(normalized):
        parsed = int(normalized)
        parsed_kind = "integer"
    elif parsed is None and LIST_LIKE_RE.match(normalized):
        parsed_candidate = _safe_literal_eval(normalized)
        if parsed_candidate is not None and _contains_set(parsed_candidate):
            warnings.append("set_literal_kept_raw")
        elif isinstance(parsed_candidate, tuple):
            parsed = list(parsed_candidate)
            parsed_kind = "sequence"
        elif isinstance(parsed_candidate, (list, dict, str, int, float)):
            parsed = parsed_candidate
            parsed_kind = "sequence" if isinstance(parsed_candidate, list) else type(parsed_candidate).__name__
        else:
            warnings.append("unrecognized_literal")
    elif parsed is None and WORD_RE.match(normalized):
        parsed = normalized
        parsed_kind = "word"

    if parsed is None and normalized:
        warnings.append("kept_raw")

    if isinstance(parsed, list):
        normalized = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
    elif isinstance(parsed, dict):
        normalized = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    elif isinstance(parsed, str):
        normalized = parsed
    elif isinstance(parsed, int):
        normalized = str(parsed)

    variants = [normalized]
    compact = _compact_list_string(normalized)
    if compact != normalized:
        variants.append(compact)
    if raw_text.strip() and raw_text.strip() not in variants:
        variants.append(raw_text.strip())

    return CanonicalizedObject(
        raw=raw_text,
        normalized=normalized,
        parsed=parsed,
        parsed_kind=parsed_kind,
        collection_hint=collection_hint,
        size_hint=size_hint_for_object(parsed, normalized),
        robustness_variants=variants,
        warnings=warnings,
    )


def materialize_for_solver(obj: CanonicalizedObject) -> Any:
    """Return the Python value that should be passed into `solve(obj)`."""
    if obj.parsed is not None:
        return obj.parsed
    return obj.normalized
