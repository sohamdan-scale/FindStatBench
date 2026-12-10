"""Collection crawling utilities."""

from __future__ import annotations

from typing import Iterable

from findstatbench.config import PathConfig
from findstatbench.parsing.schema import CrawlRecord, LinkRef
from findstatbench.scraping.catalog import collection_destination
from findstatbench.scraping.http import CachedHttpClient


def crawl_collection_pages(
    client: CachedHttpClient,
    paths: PathConfig,
    collection_links: Iterable[LinkRef],
) -> list[CrawlRecord]:
    """Fetch all collection HTML pages."""
    records: list[CrawlRecord] = []
    for link in collection_links:
        result = client.fetch_text(link.url, collection_destination(paths, link.url), "collection")
        records.append(result.record)
    return records

