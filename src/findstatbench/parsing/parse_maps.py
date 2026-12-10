"""Parsing for FindStat map pages."""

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
    parse_map_pairs,
)
from findstatbench.parsing.schema import CollectionRef, MapRecord
from findstatbench.utils.io import read_text, write_jsonl
from findstatbench.utils.text import collapse_whitespace, first_nonempty_line, html_to_text


LOGGER = logging.getLogger(__name__)

MAP_ID_RE = re.compile(r"Mp\d{5}")
COLLECTION_ID_RE = re.compile(r"Cc\d{4}")


def _collection_refs_from_identifier(identifier_section: BeautifulSoup) -> list[CollectionRef]:
    refs: list[CollectionRef] = []
    for anchor in identifier_section.find_all("a", href=re.compile(r"/CollectionsDatabase/")):
        href = anchor.get("href", "")
        collection_id_match = COLLECTION_ID_RE.search(href)
        slug = href.rstrip("/").split("/")[-1] if "/CollectionsDatabase/" in href else None
        refs.append(
            CollectionRef(
                name=collapse_whitespace(anchor.get_text(" ", strip=True)),
                url=f"https://www.findstat.org{href}",
                collection_id=collection_id_match.group(0) if collection_id_match else None,
                slug=slug if slug and not slug.startswith("Cc") else None,
            )
        )
    return refs


def parse_map_html(html: str, url: str, source_path: str) -> MapRecord:
    """Parse one FindStat map page."""
    soup = BeautifulSoup(html, "html.parser")
    sections = parse_labeled_sections(soup)
    warnings: list[str] = []

    identifier_section = sections.get("Identifier")
    if identifier_section is None:
        raise ValueError(f"Missing Identifier section for map page {url}")

    identifier_anchor = identifier_section.find("a", href=re.compile(r"/MapsDatabase/Mp\d{5}/?"))
    if identifier_anchor is None:
        raise ValueError(f"Missing map identifier anchor for {url}")
    map_id_match = MAP_ID_RE.search(identifier_anchor.get("href", ""))
    if map_id_match is None:
        raise ValueError(f"Could not parse map identifier for {url}")
    map_id = map_id_match.group(0)

    collection_refs = _collection_refs_from_identifier(identifier_section)
    if len(collection_refs) < 2:
        warnings.append("missing_domain_or_codomain")
    domain = collection_refs[0] if collection_refs else CollectionRef(name="Unknown", url="")
    codomain = collection_refs[1] if len(collection_refs) > 1 else CollectionRef(name="Unknown", url="")

    title_node = identifier_section.find("small")
    title = collapse_whitespace(title_node.get_text(" ", strip=True)) if title_node is not None else ""
    description = html_to_text(sections.get("Description"))
    if not title:
        title = first_nonempty_line(description) or map_id
        warnings.append("missing_identifier_title")

    raw_images = extract_raw_data(sections.get("Images"))
    image_pairs, pair_warnings = parse_map_pairs(raw_images, domain.name, codomain.name)
    warnings.extend(pair_warnings)

    code_node = sections.get("Sage code") or sections.get("Code")
    code_snippet = None
    if code_node is not None:
        pre = code_node.find("pre")
        code_snippet = pre.get_text("\n", strip=False).strip() if pre is not None else html_to_text(code_node)

    created = html_to_text(sections.get("Created")) or None
    updated = html_to_text(sections.get("Updated")) or None
    properties_text = html_to_text(sections.get("Properties"))
    properties = [collapse_whitespace(part) for part in properties_text.split(",") if collapse_whitespace(part)]

    return MapRecord(
        map_id=map_id,
        url=url,
        title=title,
        full_description=description,
        domain=domain,
        codomain=codomain,
        references=extract_references(sections.get("References")),
        code_snippet=code_snippet,
        properties=properties,
        weight=html_to_text(sections.get("Weight")) or None,
        created=created,
        updated=updated,
        image_pairs=image_pairs,
        related_links=extract_related_links(soup, "https://www.findstat.org", exclude_identifiers=[map_id]),
        source_path=source_path,
        parse_warnings=warnings,
    )


def parse_map_files(paths: PathConfig | None = None) -> dict[str, int]:
    """Parse all crawled map files and return summary counts."""
    path_config = paths or default_paths()
    parsed_count = 0
    image_pair_count = 0

    def iter_rows() -> Iterator[dict[str, object]]:
        nonlocal parsed_count, image_pair_count
        for path in sorted(path_config.raw_maps_dir.glob("Mp*.html")):
            map_id = path.stem
            url = f"https://www.findstat.org/MapsDatabase/{map_id}/"
            try:
                record = parse_map_html(read_text(path), url=url, source_path=str(path))
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Failed to parse %s: %s", path, exc)
                continue
            parsed_count += 1
            image_pair_count += len(record.image_pairs)
            yield asdict(record)

    write_jsonl(path_config.parsed_maps_path, iter_rows())
    LOGGER.info("Parsed %s map pages", parsed_count)
    return {"count": parsed_count, "image_pairs": image_pair_count}
