"""Text normalization helpers."""

from __future__ import annotations

import re
from html import unescape
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup, Tag


WHITESPACE_RE = re.compile(r"\s+")
NON_WORD_RE = re.compile(r"[^A-Za-z0-9._-]+")


def collapse_whitespace(text: str) -> str:
    """Collapse repeated whitespace and trim edges."""
    return WHITESPACE_RE.sub(" ", unescape(text)).strip()


def normalize_multiline(text: str) -> str:
    """Normalize a multiline block while preserving paragraph breaks."""
    lines = [collapse_whitespace(line) for line in text.splitlines()]
    cleaned = [line for line in lines if line]
    return "\n".join(cleaned)


def safe_filename(text: str, suffix: str = "") -> str:
    """Convert arbitrary text to a conservative filename."""
    stem = NON_WORD_RE.sub("_", text.strip()).strip("._") or "item"
    return stem + suffix


def heading_to_key(text: str) -> str:
    """Convert heading text to a normalized dictionary key."""
    return safe_filename(text.lower()).replace(".", "").replace("-", "_")


def first_nonempty_line(text: str) -> str:
    """Return the first non-empty line from a block."""
    for line in text.splitlines():
        stripped = collapse_whitespace(line)
        if stripped:
            return stripped
    return ""


def html_to_text(node: Tag | BeautifulSoup | None, separator: str = "\n") -> str:
    """Extract normalized text from a BeautifulSoup node."""
    if node is None:
        return ""
    return normalize_multiline(node.get_text(separator=separator, strip=True))


def lines_from_text(text: str) -> list[str]:
    """Split multiline text into non-empty normalized lines."""
    return [collapse_whitespace(line) for line in text.splitlines() if collapse_whitespace(line)]


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    """Dedupe strings while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def relative_to_root(path: Path, root: Path) -> str:
    """Return a display-friendly path relative to the repository root."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)

