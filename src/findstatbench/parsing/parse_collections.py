"""Parsing for FindStat collection pages."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterator
from urllib.parse import urljoin

from bs4 import BeautifulSoup, NavigableString, Tag

from findstatbench.config import PathConfig, default_paths
from findstatbench.parsing.schema import CollectionRecord, LinkRef
from findstatbench.utils.io import read_text, write_jsonl
from findstatbench.utils.text import collapse_whitespace, html_to_text, lines_from_text


LOGGER = logging.getLogger(__name__)


QUERY_RE = re.compile(r"Queries for\s+(.*?):")


def _section_text_by_h1(content: Tag) -> dict[str, str]:
    sections: dict[str, str] = {}
    for heading in content.find_all("h1"):
        title = collapse_whitespace(heading.get_text(" ", strip=True))
        parts: list[str] = []
        for sibling in heading.next_siblings:
            if isinstance(sibling, Tag) and sibling.name == "h1":
                break
            if isinstance(sibling, NavigableString):
                text = collapse_whitespace(str(sibling))
                if text:
                    parts.append(text)
            elif isinstance(sibling, Tag):
                text = html_to_text(sibling)
                if text:
                    parts.append(text)
        sections[title] = "\n".join(part for part in parts if part)
    return sections


def parse_collection_html(html: str, url: str, source_path: str, collection_id: str | None = None) -> CollectionRecord:
    """Parse one FindStat collection HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    content = soup.select_one("#content") or soup
    warnings: list[str] = []

    query_paragraph = None
    for paragraph in content.find_all("p"):
        text = collapse_whitespace(paragraph.get_text(" ", strip=True))
        if text.startswith("Queries for "):
            query_paragraph = paragraph
            break

    slug = url.rstrip("/").split("/")[-1]
    display_name = slug
    browse_links: list[LinkRef] = []
    if query_paragraph is not None:
        query_text = collapse_whitespace(query_paragraph.get_text(" ", strip=True))
        match = QUERY_RE.search(query_text)
        if match is not None:
            display_name = match.group(1)
        browse_links = [
            LinkRef(label=collapse_whitespace(anchor.get_text(" ", strip=True)), url=urljoin(url, anchor.get("href", "")))
            for anchor in query_paragraph.find_all("a", href=True)
        ]
    else:
        warnings.append("missing_query_paragraph")

    sections = _section_text_by_h1(content)
    definition = sections.get("Definition & Example", "")
    technical_info = sections.get("Technical information for database usage", "")
    additional = sections.get("Additional information", "")

    example_objects = [
        collapse_whitespace(node.get_text(" ", strip=True))
        for node in content.find_all(["tt", "code"])
        if collapse_whitespace(node.get_text(" ", strip=True))
    ]

    encoding_details = [
        line
        for line in lines_from_text(technical_info)
        if any(keyword in line.lower() for keyword in ["represented", "graded", "database contains", "uniquely"])
    ]
    enumerative_info = [
        line
        for line in lines_from_text("\n".join([definition, additional, technical_info]))
        if line.startswith("There are ") or "database contains" in line.lower()
    ]
    canonicalization_notes = [
        line
        for line in lines_from_text("\n".join([definition, technical_info]))
        if any(keyword in line.lower() for keyword in ["represented", "notation", "list", "word", "tuple", "encoding"])
    ]

    return CollectionRecord(
        collection_id=collection_id,
        slug=slug,
        display_name=display_name,
        url=url,
        definition=definition,
        example_objects=example_objects,
        encoding_details=encoding_details,
        enumerative_info=enumerative_info,
        browse_links=browse_links,
        canonicalization_notes=canonicalization_notes,
        section_text=sections,
        source_path=source_path,
        parse_warnings=warnings,
    )


def parse_collection_files(paths: PathConfig | None = None) -> dict[str, int]:
    """Parse all crawled collection files and return summary counts."""
    path_config = paths or default_paths()
    parsed_count = 0

    def iter_rows() -> Iterator[dict[str, object]]:
        nonlocal parsed_count
        for path in sorted(path_config.raw_collections_dir.glob("*.html")):
            slug = path.stem
            url = f"https://www.findstat.org/CollectionsDatabase/{slug}/"
            record = parse_collection_html(read_text(path), url=url, source_path=str(path))
            parsed_count += 1
            yield asdict(record)

    write_jsonl(path_config.parsed_collections_path, iter_rows())
    LOGGER.info("Parsed %s collection pages", parsed_count)
    return {"count": parsed_count}
