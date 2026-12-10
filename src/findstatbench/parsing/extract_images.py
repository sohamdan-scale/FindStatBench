"""Helpers for labeled sections and visible example extraction."""

from __future__ import annotations

import re
from typing import Iterable
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from findstatbench.parsing.schema import CanonicalObjectPayload, ImagePair, LinkRef
from findstatbench.utils.canonicalize import CanonicalizedObject, canonicalize_object
from findstatbench.utils.text import collapse_whitespace, html_to_text, lines_from_text


IDENTIFIER_RE = re.compile(r"(St\d{6}|Mp\d{5}|Cc\d{4})")


def payload_from_canonical(obj: CanonicalizedObject) -> CanonicalObjectPayload:
    """Convert a canonicalized object to the shared schema payload."""
    return CanonicalObjectPayload(
        raw=obj.raw,
        normalized=obj.normalized,
        parsed=obj.parsed,
        parsed_kind=obj.parsed_kind,
        collection_hint=obj.collection_hint,
        size_hint=obj.size_hint,
        robustness_variants=obj.robustness_variants,
        warnings=obj.warnings,
    )


def parse_labeled_sections(soup: BeautifulSoup) -> dict[str, Tag]:
    """Parse FindStat's two-column label/value layout."""
    table = soup.select_one("#content_form .table") or soup.select_one("#content_form")
    if table is None:
        return {}

    sections: dict[str, Tag] = {}
    rows = table.find_all("div", class_="all_width", recursive=False)
    for row in rows:
        label_node = row.find("div", class_="description_column", recursive=False)
        if label_node is None:
            continue
        label = collapse_whitespace(label_node.get_text(" ", strip=True))
        value_node = label_node.find_next_sibling("div")
        if label and value_node is not None:
            sections[label] = value_node
    return sections


def extract_raw_data(node: Tag | None) -> str:
    """Return the contents of FindStat's hidden raw data block."""
    if node is None:
        return ""
    raw = node.select_one("#raw_data")
    if raw is not None:
        return raw.get_text("\n", strip=False)
    return html_to_text(node)


def parse_statistic_pairs(raw_data: str, collection_hint: str | None) -> tuple[list[ImagePair], list[str]]:
    """Parse `object => integer` lines."""
    pairs: list[ImagePair] = []
    warnings: list[str] = []
    for line in raw_data.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "=>" not in stripped:
            warnings.append(f"ignored_line:{stripped}")
            continue
        lhs, rhs = stripped.split("=>", 1)
        input_object = canonicalize_object(lhs, collection_hint=collection_hint)
        rhs_value = collapse_whitespace(rhs)
        output_int = None
        try:
            output_int = int(rhs_value)
        except ValueError:
            warnings.append(f"non_integer_output:{rhs_value}")
            continue
        pairs.append(
            ImagePair(
                input_object=payload_from_canonical(input_object),
                output_raw=rhs_value,
                output_int=output_int,
                size_hint=input_object.size_hint,
            )
        )
    return pairs, warnings


def parse_map_pairs(
    raw_data: str,
    domain_hint: str | None,
    codomain_hint: str | None,
) -> tuple[list[ImagePair], list[str]]:
    """Parse `object => object` lines."""
    pairs: list[ImagePair] = []
    warnings: list[str] = []
    for line in raw_data.splitlines():
        stripped = line.rstrip("\n")
        if not stripped.strip():
            continue
        if "=>" not in stripped:
            warnings.append(f"ignored_line:{stripped.strip()}")
            continue
        lhs, rhs = stripped.split("=>", 1)
        input_object = canonicalize_object(lhs, collection_hint=domain_hint)
        output_object = canonicalize_object(rhs, collection_hint=codomain_hint)
        pairs.append(
            ImagePair(
                input_object=payload_from_canonical(input_object),
                output_raw=output_object.normalized,
                output_object=payload_from_canonical(output_object),
                size_hint=input_object.size_hint,
            )
        )
    return pairs, warnings


def extract_references(node: Tag | None) -> list[str]:
    """Extract reference entries from a section."""
    if node is None:
        return []
    items = [collapse_whitespace(item.get_text(" ", strip=True)) for item in node.find_all("li")]
    if items:
        return [item for item in items if item]
    return lines_from_text(html_to_text(node))


def extract_related_links(
    soup: BeautifulSoup,
    base_url: str,
    exclude_identifiers: Iterable[str],
) -> list[LinkRef]:
    """Extract related statistic/map links from the page body."""
    excluded = set(exclude_identifiers)
    results: list[LinkRef] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "")
        match = IDENTIFIER_RE.search(href)
        if match is None:
            continue
        identifier = match.group(1)
        if identifier in excluded:
            continue
        if not (identifier.startswith("St") or identifier.startswith("Mp")):
            continue
        url = urljoin(base_url, href)
        label = collapse_whitespace(anchor.get_text(" ", strip=True)) or identifier
        if any(existing.url == url for existing in results):
            continue
        results.append(LinkRef(label=label, url=url))
    return results

