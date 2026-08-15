"""Persist the assistant conversation across app restarts.

Two parallel records are stored in one JSON file under ``~/.ember_gs``:

* ``transcript`` — display events (user / assistant / tool / thinking rows)
  used to re-render the chat view on startup.
* ``messages`` — a text-only role/content history re-fed to the model as
  context (valid for both the Anthropic and OpenAI message shapes).

Both are capped so the file (and the restored model context) stays small.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

MAX_MESSAGES = 40
MAX_TRANSCRIPT = 200


def default_path() -> Path:
    override = os.environ.get("EMBER_GS_ASSISTANT_HISTORY")
    if override:
        return Path(override)
    return Path.home() / ".ember_gs" / "assistant_history.json"


def save_history(transcript: list[dict], messages: list[dict],
                 path: Path | None = None) -> None:
    p = path or default_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "transcript": transcript[-MAX_TRANSCRIPT:],
            "messages": messages[-MAX_MESSAGES:],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    except OSError:
        pass  # persistence is best-effort; never break the app over it


def load_history(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    p = path or default_path()
    try:
        payload = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return [], []
    if not isinstance(payload, dict):
        return [], []
    transcript = payload.get("transcript") or []
    messages = payload.get("messages") or []
    if not isinstance(transcript, list) or not isinstance(messages, list):
        return [], []
    messages = [m for m in messages
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str)][-MAX_MESSAGES:]
    transcript = [t for t in transcript if isinstance(t, dict)][-MAX_TRANSCRIPT:]
    return transcript, messages


def clear_history(path: Path | None = None) -> None:
    p = path or default_path()
    try:
        p.unlink(missing_ok=True)
    except OSError:
        pass
