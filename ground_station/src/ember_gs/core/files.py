"""Where the ground station keeps its files, and small JSON documents in there."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def data_folder() -> Path:
    """``Ember/Ground Station`` in the user's own folder, next to the designs and runs of Ember Studio."""
    return Path(os.environ.get("EMBER_GS_DATA") or Path.home() / "Ember" / "Ground Station")


def read_json(path: Path, default: Any) -> Any:
    """A document that cannot be read counts as missing, but is kept under another name."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return document if isinstance(document, type(default)) else default
    except FileNotFoundError:
        return default
    except (OSError, ValueError):
        try:
            path.replace(path.with_suffix(".damaged"))
        except OSError:
            pass
        return default


def write_json(path: Path, document: Any) -> None:
    """Whole or not at all: a crash in the middle leaves the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".new")
    draft.write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(draft, path)
