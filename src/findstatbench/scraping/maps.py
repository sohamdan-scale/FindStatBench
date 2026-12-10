"""Map crawling utilities."""

from __future__ import annotations

from typing import Iterable

from findstatbench.config import PathConfig
from findstatbench.parsing.schema import CatalogEntry, CrawlRecord
from findstatbench.scraping.catalog import maps_destination
from findstatbench.scraping.http import CachedHttpClient


def crawl_map_pages(
    client: CachedHttpClient,
    paths: PathConfig,
    catalog: Iterable[CatalogEntry],
) -> list[CrawlRecord]:
    """Fetch all map HTML pages."""
    records: list[CrawlRecord] = []
    for entry in catalog:
        result = client.fetch_text(entry.url, maps_destination(paths, entry.identifier), "map")
        records.append(result.record)
    return records

