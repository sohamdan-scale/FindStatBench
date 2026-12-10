"""HTTP client with caching, retries, and polite rate limiting."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

from findstatbench.config import CrawlSettings
from findstatbench.parsing.schema import CrawlRecord
from findstatbench.utils.hashing import sha256_text
from findstatbench.utils.io import atomic_write_text, ensure_parent


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class FetchResult:
    """The result of fetching one URL."""

    text: str
    record: CrawlRecord


class CachedHttpClient:
    """A small cached HTTP client for FindStat's static pages."""

    def __init__(self, settings: CrawlSettings) -> None:
        self.settings = settings
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.8",
            }
        )
        self._last_request_started = 0.0

    def close(self) -> None:
        """Close the underlying session."""
        self.session.close()

    def _throttle(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_request_started
        if elapsed < self.settings.min_delay_seconds:
            time.sleep(self.settings.min_delay_seconds - elapsed)
        self._last_request_started = time.monotonic()

    def fetch_text(self, url: str, destination: Path, kind: str, force: bool | None = None) -> FetchResult:
        """Fetch text content unless it already exists on disk."""
        force_effective = self.settings.force if force is None else force
        if destination.exists() and not force_effective:
            text = destination.read_text(encoding="utf-8")
            return FetchResult(
                text=text,
                record=CrawlRecord(
                    url=url,
                    local_path=str(destination),
                    kind=kind,
                    status_code=200,
                    fetched_at=datetime.now(UTC).isoformat(),
                    sha256=sha256_text(text),
                    content_type=None,
                    from_cache=True,
                    bytes_written=len(text.encode("utf-8")),
                ),
            )

        ensure_parent(destination)

        last_error: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                self._throttle()
                response = self.session.get(url, timeout=self.settings.timeout_seconds)
                response.raise_for_status()
                response.encoding = response.encoding or "utf-8"
                text = response.text
                atomic_write_text(destination, text)
                LOGGER.info("Fetched %s -> %s", url, destination)
                return FetchResult(
                    text=text,
                    record=CrawlRecord(
                        url=url,
                        local_path=str(destination),
                        kind=kind,
                        status_code=response.status_code,
                        fetched_at=datetime.now(UTC).isoformat(),
                        sha256=sha256_text(text),
                        content_type=response.headers.get("Content-Type"),
                        from_cache=False,
                        bytes_written=len(text.encode("utf-8")),
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt >= self.settings.max_retries:
                    break
                sleep_seconds = self.settings.backoff_base_seconds ** attempt
                LOGGER.warning(
                    "Fetch attempt %s/%s failed for %s: %s; retrying in %.2fs",
                    attempt,
                    self.settings.max_retries,
                    url,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
        raise RuntimeError(f"Failed to fetch {url}") from last_error

