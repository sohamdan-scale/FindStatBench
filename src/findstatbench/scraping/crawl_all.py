"""Top-level FindStat crawling pipeline."""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import UTC, datetime

from findstatbench.config import CrawlSettings, PathConfig, default_paths
from findstatbench.scraping.catalog import (
    discover_collection_links,
    discover_maps_catalog,
    discover_statistics_catalog,
    fetch_seed_pages,
)
from findstatbench.scraping.collections import crawl_collection_pages
from findstatbench.scraping.http import CachedHttpClient
from findstatbench.scraping.maps import crawl_map_pages
from findstatbench.scraping.statistics import crawl_statistic_pages
from findstatbench.utils.io import ensure_dir, write_json


LOGGER = logging.getLogger(__name__)


def crawl_all(paths: PathConfig | None = None, settings: CrawlSettings | None = None) -> dict[str, object]:
    """Crawl FindStat's relevant static pages and write a crawl manifest."""
    path_config = paths or default_paths()
    crawl_settings = settings or CrawlSettings()

    for directory in [
        path_config.raw_dir,
        path_config.raw_collections_dir,
        path_config.raw_statistics_dir,
        path_config.raw_maps_dir,
        path_config.raw_catalogs_dir,
    ]:
        ensure_dir(directory)

    client = CachedHttpClient(crawl_settings)
    try:
        seed_results, homepage_counts = fetch_seed_pages(client, path_config)
        collections_index_html = seed_results[1].text
        statistics_index_html = seed_results[2].text
        maps_index_html = seed_results[3].text

        collection_links = discover_collection_links(collections_index_html, crawl_settings)
        stats_catalog_result, stats_catalog = discover_statistics_catalog(statistics_index_html, client, path_config)
        maps_catalog_result, maps_catalog = discover_maps_catalog(maps_index_html, client, path_config)

        collection_records = crawl_collection_pages(client, path_config, collection_links)
        statistic_records = crawl_statistic_pages(client, path_config, stats_catalog)
        map_records = crawl_map_pages(client, path_config, maps_catalog)
    finally:
        client.close()

    records = [
        *(result.record for result in seed_results),
        stats_catalog_result.record,
        maps_catalog_result.record,
        *collection_records,
        *statistic_records,
        *map_records,
    ]

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": {
            **homepage_counts,
            "discovered_statistics_count": len(stats_catalog),
            "discovered_maps_count": len(maps_catalog),
            "discovered_collections_count": len(collection_links),
        },
        "catalogs": {
            "statistics": [asdict(entry) for entry in stats_catalog],
            "maps": [asdict(entry) for entry in maps_catalog],
            "collections": [asdict(link) for link in collection_links],
        },
        "records": [asdict(record) for record in records],
    }
    write_json(path_config.crawl_manifest_path, manifest)
    LOGGER.info("Wrote crawl manifest to %s", path_config.crawl_manifest_path)
    return manifest

