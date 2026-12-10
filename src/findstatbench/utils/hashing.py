"""Stable hashing helpers."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def sha256_text(text: str) -> str:
    """Return the SHA-256 hash of a text string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_json_hash(value: Any) -> str:
    """Hash JSON-serializable content deterministically."""
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_text(payload)


def short_hash(value: Any, length: int = 12) -> str:
    """Return a shortened deterministic hash."""
    return stable_json_hash(value)[:length]

