"""Catalog discovery from FindStat's static index pages."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from findstatbench.config import CrawlSettings, PathConfig
from findstatbench.parsing.schema import CatalogEntry, LinkRef
from findstatbench.scraping.http import CachedHttpClient, FetchResult
from findstatbench.utils.text import collapse_whitespace, safe_filename


LOGGER = logging.getLogger(__name__)

COUNT_RE = re.compile(r"There are\s+(\d+)\s+(statistics|maps|collections)", re.IGNORECASE)
CURRENTLY_CONTAINS_RE = re.compile(
    r"currently contains\s+(\d+)\s+statistics\s+and\s+(\d+)\s+maps\s+on\s+(\d+)\s+collections",
    re.IGNORECASE,
)


def _page_url(settings: CrawlSettings, path: str) -> str:
    return urljoin(settings.base_url.rstrip("/") + "/", path.lstrip("/"))


def _extract_count(text: str, label: str) -> int | None:
    for match in COUNT_RE.finditer(text):
        if match.group(2).lower() == label.lower():
            return int(match.group(1))
    return None


def fetch_seed_pages(client: CachedHttpClient, paths: PathConfig) -> tuple[list[FetchResult], dict[str, int | None]]:
    """Fetch the homepage and database landing pages."""
    seed_specs = [
        ("homepage", _page_url(client.settings, "/"), paths.raw_dir / "homepage.html"),
        ("collections_index", _page_url(client.settings, "/CollectionsDatabase/"), paths.raw_dir / "collections_database.html"),
        ("statistics_index", _page_url(client.settings, "/StatisticsDatabase/"), paths.raw_dir / "statistics_database.html"),
        ("maps_index", _page_url(client.settings, "/MapsDatabase/"), paths.raw_dir / "maps_database.html"),
    ]
    results = [client.fetch_text(url, destination, kind) for kind, url, destination in seed_specs]
    homepage_text = BeautifulSoup(results[0].text, "html.parser").get_text(" ", strip=True)
    counts = {
        "raw_statistics_count": _extract_count(homepage_text, "statistics"),
        "raw_maps_count": _extract_count(homepage_text, "maps"),
        "raw_collections_count": _extract_count(homepage_text, "collections"),
    }
    if not all(value is not None for value in counts.values()):
        current_match = CURRENTLY_CONTAINS_RE.search(homepage_text)
        if current_match is not None:
            counts = {
                "raw_statistics_count": int(current_match.group(1)),
                "raw_maps_count": int(current_match.group(2)),
                "raw_collections_count": int(current_match.group(3)),
            }
    return results, counts


def discover_collection_links(collections_index_html: str, settings: CrawlSettings) -> list[LinkRef]:
    """Extract collection page links from `/CollectionsDatabase/`."""
    soup = BeautifulSoup(collections_index_html, "html.parser")
    results: list[LinkRef] = []
    for anchor in soup.select('a[href^="/CollectionsDatabase/"]'):
        href = anchor.get("href", "")
        if href.rstrip("/") == "/CollectionsDatabase":
            continue
        if "/CollectionsDatabase/Cc" in href:
            continue
        label = collapse_whitespace(anchor.get_text(" ", strip=True))
        if not label:
            continue
        url = urljoin(settings.base_url, href)
        if any(existing.url == url for existing in results):
            continue
        results.append(LinkRef(label=label, url=url))
    return results


def _extract_catalog_asset(index_html: str, asset_filename: str) -> str | None:
    soup = BeautifulSoup(index_html, "html.parser")
    for script in soup.find_all("script", src=True):
        src = script.get("src", "")
        if src.endswith(asset_filename):
            return src
    return None


def _parse_js_assignment(asset_text: str) -> list[dict[str, object]]:
    _, _, rhs = asset_text.partition("=")
    payload = rhs.strip().rstrip(";")
    return json.loads(payload)


def fetch_catalog_asset(
    client: CachedHttpClient,
    asset_path: str,
    destination: Path,
    kind: str,
) -> FetchResult:
    """Fetch a static JS catalog asset referenced by a database page."""
    url = urljoin(client.settings.base_url, asset_path)
    return client.fetch_text(url, destination, kind)


def discover_statistics_catalog(
    statistics_index_html: str,
    client: CachedHttpClient,
    paths: PathConfig,
) -> tuple[FetchResult, list[CatalogEntry]]:
    """Load the statistics catalog entries from FindStat's static asset."""
    asset_path = _extract_catalog_asset(statistics_index_html, "all_stats.json")
    if asset_path is None:
        raise RuntimeError("Could not locate all_stats.json in statistics index page")
    fetch_result = fetch_catalog_asset(
        client,
        asset_path,
        paths.raw_catalogs_dir / "all_stats.js",
        "statistics_catalog",
    )
    raw_entries = _parse_js_assignment(fetch_result.text)
    entries: list[CatalogEntry] = []
    for row in raw_entries:
        identifier = str(row["identifier"])
        entries.append(
            CatalogEntry(
                identifier=identifier,
                url=_page_url(client.settings, f"/StatisticsDatabase/{identifier}/"),
                domain=str(row.get("domain") or ""),
                name=str(row.get("name") or ""),
                source_asset=asset_path,
            )
        )
    LOGGER.info("Discovered %s statistic catalog entries", len(entries))
    return fetch_result, entries


def discover_maps_catalog(
    maps_index_html: str,
    client: CachedHttpClient,
    paths: PathConfig,
) -> tuple[FetchResult, list[CatalogEntry]]:
    """Load the maps catalog entries from FindStat's static asset."""
    asset_path = _extract_catalog_asset(maps_index_html, "all_maps.json")
    if asset_path is None:
        raise RuntimeError("Could not locate all_maps.json in maps index page")
    fetch_result = fetch_catalog_asset(client, asset_path, paths.raw_catalogs_dir / "all_maps.js", "maps_catalog")
    raw_entries = _parse_js_assignment(fetch_result.text)
    entries: list[CatalogEntry] = []
    for row in raw_entries:
        identifier = str(row["identifier"])
        entries.append(
            CatalogEntry(
                identifier=identifier,
                url=_page_url(client.settings, f"/MapsDatabase/{identifier}/"),
                domain=str(row.get("domain") or ""),
                codomain=str(row.get("codomain") or ""),
                properties=str(row.get("properties") or ""),
                name=str(row.get("name") or ""),
                source_asset=asset_path,
            )
        )
    LOGGER.info("Discovered %s map catalog entries", len(entries))
    return fetch_result, entries


def collection_destination(paths: PathConfig, url: str) -> Path:
    """Return the stable raw HTML destination for a collection page."""
    slug = safe_filename(url.rstrip("/").split("/")[-1], suffix=".html")
    return paths.raw_collections_dir / slug


def statistics_destination(paths: PathConfig, identifier: str) -> Path:
    """Return the stable raw HTML destination for a statistic page."""
    return paths.raw_statistics_dir / f"{identifier}.html"


def maps_destination(paths: PathConfig, identifier: str) -> Path:
    """Return the stable raw HTML destination for a map page."""
    return paths.raw_maps_dir / f"{identifier}.html"
