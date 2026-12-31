"""Tiny .env loader (no dependency): KEY=VALUE lines into os.environ.

Looked up at the project root (next to pyproject.toml) and in the current
working directory. Values already present in the real environment are never
overridden, so an exported ANTHROPIC_API_KEY still wins over the file.
"""

from __future__ import annotations

import os
from pathlib import Path


def _parse_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    if line.startswith("export "):
        line = line[len("export "):]
    key, _, value = line.partition("=")
    key = key.strip()
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not key:
        return None
    return key, value


def load_dotenv() -> list[str]:
    """Load .env files; returns the list of keys actually set."""
    candidates = [
        Path(__file__).resolve().parents[3] / ".env",  # ground_station/.env
        Path.cwd() / ".env",
    ]
    loaded: list[str] = []
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8-sig")     # Notepad writes a mark in front
        except (OSError, UnicodeDecodeError):
            continue
        for line in text.splitlines():
            parsed = _parse_line(line)
            if parsed is None:
                continue
            key, value = parsed
            if key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
    return loaded
