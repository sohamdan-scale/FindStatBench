"""Statistic crawling utilities."""

from __future__ import annotations

from typing import Iterable

from findstatbench.config import PathConfig
from findstatbench.parsing.schema import CatalogEntry, CrawlRecord
from findstatbench.scraping.catalog import statistics_destination
from findstatbench.scraping.http import CachedHttpClient


def crawl_statistic_pages(
    client: CachedHttpClient,
    paths: PathConfig,
    catalog: Iterable[CatalogEntry],
) -> list[CrawlRecord]:
    """Fetch all statistic HTML pages."""
    records: list[CrawlRecord] = []
    for entry in catalog:
        result = client.fetch_text(entry.url, statistics_destination(paths, entry.identifier), "statistic")
        records.append(result.record)
    return records

