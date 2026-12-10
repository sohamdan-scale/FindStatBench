"""Filesystem and serialization utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Iterator


def ensure_dir(path: Path) -> Path:
    """Create a directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: Path) -> Path:
    """Create a file's parent directory and return the original path."""
    ensure_dir(path.parent)
    return path


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    return value


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically."""
    ensure_parent(path)
    with NamedTemporaryFile("w", encoding=encoding, delete=False, dir=path.parent) as handle:
        handle.write(content)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def read_text(path: Path, encoding: str = "utf-8") -> str:
    """Read a UTF-8 text file."""
    return path.read_text(encoding=encoding)


def write_json(path: Path, data: Any, indent: int = 2, sort_keys: bool = True) -> None:
    """Write JSON atomically."""
    content = json.dumps(_to_jsonable(data), indent=indent, sort_keys=sort_keys, ensure_ascii=False)
    atomic_write_text(path, content + "\n")


def read_json(path: Path) -> Any:
    """Load JSON from disk."""
    return json.loads(read_text(path))


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    """Write JSONL atomically."""
    ensure_parent(path)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        wrote_any = False
        for row in rows:
            handle.write(json.dumps(_to_jsonable(row), sort_keys=True, ensure_ascii=False))
            handle.write("\n")
            wrote_any = True
        temp_path = Path(handle.name)
    if not wrote_any:
        temp_path.write_text("", encoding="utf-8")
    temp_path.replace(path)


def read_jsonl(path: Path) -> list[Any]:
    """Read JSONL records from disk."""
    return list(iter_jsonl(path))


def iter_jsonl(path: Path) -> Iterator[Any]:
    """Stream JSONL records from disk."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)
