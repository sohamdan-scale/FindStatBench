"""Parsing for FindStat statistic pages."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict
from typing import Iterator

from bs4 import BeautifulSoup

from findstatbench.config import PathConfig, default_paths
from findstatbench.parsing.extract_images import (
    extract_raw_data,
    extract_references,
    extract_related_links,
    parse_labeled_sections,
    parse_statistic_pairs,
)
from findstatbench.parsing.schema import CollectionRef, StatisticRecord
from findstatbench.utils.io import read_text, write_jsonl
from findstatbench.utils.text import collapse_whitespace, first_nonempty_line, html_to_text


LOGGER = logging.getLogger(__name__)

STATISTIC_ID_RE = re.compile(r"St\d{6}")
COLLECTION_ID_RE = re.compile(r"Cc\d{4}")


def _parse_collection_ref(identifier_node_text: BeautifulSoup) -> CollectionRef:
    anchor = identifier_node_text.find("a", href=re.compile(r"/CollectionsDatabase/"))
    if anchor is None:
        return CollectionRef(name="Unknown", url="", collection_id=None, slug=None)
    href = anchor.get("href", "")
    url = f"https://www.findstat.org{href}"
    collection_id_match = COLLECTION_ID_RE.search(href)
    slug = href.rstrip("/").split("/")[-1] if "/CollectionsDatabase/" in href else None
    return CollectionRef(
        name=collapse_whitespace(anchor.get_text(" ", strip=True)),
        url=url,
        collection_id=collection_id_match.group(0) if collection_id_match else None,
        slug=slug if slug and not slug.startswith("Cc") else None,
    )


def parse_statistic_html(html: str, url: str, source_path: str) -> StatisticRecord:
    """Parse one FindStat statistic page."""
    soup = BeautifulSoup(html, "html.parser")
    sections = parse_labeled_sections(soup)
    warnings: list[str] = []

    identifier_section = sections.get("Identifier")
    if identifier_section is None:
        raise ValueError(f"Missing Identifier section for statistic page {url}")

    identifier_anchor = identifier_section.find("a", href=re.compile(r"/StatisticsDatabase/St\d{6}/?"))
    if identifier_anchor is None:
        raise ValueError(f"Missing statistic identifier anchor for {url}")
    statistic_id_match = STATISTIC_ID_RE.search(identifier_anchor.get("href", ""))
    if statistic_id_match is None:
        raise ValueError(f"Could not parse statistic identifier for {url}")
    statistic_id = statistic_id_match.group(0)

    collection = _parse_collection_ref(identifier_section)

    description = html_to_text(sections.get("Description"))
    title = first_nonempty_line(description)
    if not title:
        title = statistic_id
        warnings.append("missing_description")

    raw_values = extract_raw_data(sections.get("Values"))
    image_pairs, pair_warnings = parse_statistic_pairs(raw_values, collection.name)
    warnings.extend(pair_warnings)

    code_node = sections.get("Code") or sections.get("Sage code")
    code_snippet = None
    if code_node is not None:
        pre = code_node.find("pre")
        code_snippet = pre.get_text("\n", strip=False).strip() if pre is not None else html_to_text(code_node)

    created = html_to_text(sections.get("Created")) or None
    updated = html_to_text(sections.get("Updated")) or None
    related_links = extract_related_links(soup, "https://www.findstat.org", exclude_identifiers=[statistic_id])

    example_values = [pair.output_int for pair in image_pairs[:10] if pair.output_int is not None]

    return StatisticRecord(
        statistic_id=statistic_id,
        url=url,
        title=title,
        description_first_line=title,
        full_description=description,
        collection=collection,
        references=extract_references(sections.get("References")),
        code_snippet=code_snippet,
        created=created,
        updated=updated,
        image_pairs=image_pairs,
        related_links=related_links,
        example_values=example_values,
        contributor_metadata={"created": created, "updated": updated},
        source_path=source_path,
        parse_warnings=warnings,
    )


def parse_statistic_files(paths: PathConfig | None = None) -> dict[str, int]:
    """Parse all crawled statistic files and return summary counts."""
    path_config = paths or default_paths()
    parsed_count = 0
    image_pair_count = 0

    def iter_rows() -> Iterator[dict[str, object]]:
        nonlocal parsed_count, image_pair_count
        for path in sorted(path_config.raw_statistics_dir.glob("St*.html")):
            statistic_id = path.stem
            url = f"https://www.findstat.org/StatisticsDatabase/{statistic_id}/"
            try:
                record = parse_statistic_html(read_text(path), url=url, source_path=str(path))
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Failed to parse %s: %s", path, exc)
                continue
            parsed_count += 1
            image_pair_count += len(record.image_pairs)
            yield asdict(record)

    write_jsonl(path_config.parsed_statistics_path, iter_rows())
    LOGGER.info("Parsed %s statistic pages", parsed_count)
    return {"count": parsed_count, "image_pairs": image_pair_count}
