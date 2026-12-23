"""Following run directories.

Everything about a run is in its files, and jobs may be started from a terminal, so the
server learns what changed by looking. That is cheap: one ``stat`` per file, and only what
was appended is read.
"""

from __future__ import annotations

import json
import os
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from ..runs import FINAL, Run, RunStore

TICK = 0.25                # s between looks at the runs a browser has open
SCAN_EVERY = 4             # ticks between looks at all the others
JUST_NOW = 10_000_000_000  # ns

# What RunStore.create writes for every run; a run.json without it belongs to something else.
_FIELDS = {"id", "kind", "name", "status", "created", "progress"}


class Entry(NamedTuple):
    version: tuple[int, int, int]
    info: dict[str, Any]


class RunIndex:
    """What every run.json says, read again only when it has changed."""

    def __init__(self, store: RunStore):
        self.store = store
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()

    def scan(self) -> dict[str, Entry]:
        """All runs, newest first."""
        try:
            names = sorted(os.listdir(self.store.root), reverse=True)
        except FileNotFoundError:
            names = []
        with self._lock:
            self._entries = {name: entry for name in names if (entry := self._read(name))}
            return self._entries

    def look(self, run_id: str) -> Entry | None:
        """One run, without a scan."""
        with self._lock:
            return self._read(run_id)

    def _read(self, run_id: str) -> Entry | None:
        path = self.store.root / run_id / "run.json"
        try:
            s = path.stat()
            version = s.st_mtime_ns, s.st_ino, s.st_size
            known = self._entries.get(run_id)
            if known and known.version == version:
                return known
            info = json.loads(path.read_bytes())
        except (OSError, ValueError):
            return None  # not a run, deleted a moment ago, or damaged
        return Entry(version, info) if isinstance(info, dict) and _FIELDS <= info.keys() else None


class Tail:
    """The lines appended to a .jsonl file since the last look."""

    def __init__(self, path: Path):
        self.path = path
        self.lines = 0  # read so far; the ``since`` that continues from here
        self._offset = 0

    def skip(self) -> None:
        self._new_lines()

    def read(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self._new_lines()]

    def _new_lines(self) -> list[bytes]:
        try:
            if self.path.stat().st_size <= self._offset:
                return []
            with open(self.path, "rb") as f:
                f.seek(self._offset)
                data = f.read()
        except FileNotFoundError:
            return []
        complete = data[: data.rfind(b"\n") + 1]  # the last line may still be on its way
        lines = complete.split(b"\n")[:-1]
        self._offset += len(complete)
        self.lines += len(lines)
        return lines


class _Followed:
    """Metrics, messages and snapshots of one run, from the moment somebody subscribed."""

    def __init__(self, run: Run):
        self.run = run
        self._tails = {"metrics": Tail(run.path / "metrics.jsonl"), "log": Tail(run.path / "log.jsonl")}
        for tail in self._tails.values():
            tail.skip()
        self._snapshots: set[int] = set()
        self._new_snapshots()

    def position(self) -> list[dict[str, Any]]:
        """Where the streams start: empty batches of rows, and the newest snapshot."""
        messages = [{"type": name, "id": self.run.id, "rows": [], "next": tail.lines} for name, tail in self._tails.items()]
        if self._snapshots:
            messages.append({"type": "snapshot", "id": self.run.id, "iteration": max(self._snapshots)})
        return messages

    def news(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for name, tail in self._tails.items():
            if rows := tail.read():
                messages.append({"type": name, "id": self.run.id, "rows": rows, "next": tail.lines})
        return messages + [{"type": "snapshot", "id": self.run.id, "iteration": i} for i in self._new_snapshots()]

    def _new_snapshots(self) -> list[int]:
        # The directory of a zip file comes last, so a snapshot that is still being written has none.
        folder = self.run.path / "rollouts"
        new = [i for i in self.run.snapshots() if i not in self._snapshots and zipfile.is_zipfile(folder / f"{i}.npz")]
        self._snapshots.update(new)
        return new


class Feed:
    """The live updates of docs/studio-api.md for one browser.

    The first batch repeats every run that is unfinished or has just changed, so nothing is
    lost between fetching the run list and opening the socket. A subscription starts at the
    current end of the run's files and says so with empty batches of rows, whose ``next``
    tells the browser how much history to fetch, and with the newest snapshot. Rows are sent
    before the news that their run has ended.
    """

    def __init__(self, index: RunIndex):
        self._index = index
        self._sent: dict[str, tuple[int, int, int]] = {}  # version of run.json each run was last sent in
        self._wanted: frozenset[str] = frozenset()
        self._followed: dict[str, _Followed] = {}
        self._ticks = 0

    def subscribe(self, run_ids: Iterable[str]) -> None:
        """Replace the previous subscription. Safe while ``poll`` runs in another thread."""
        self._wanted = frozenset(run_ids)

    def poll(self) -> list[dict[str, Any]]:
        """What happened since the last call. Reads files; meant to be called every ``TICK`` seconds."""
        runs = self._run_changes()
        wanted = self._wanted
        self._followed = {i: f for i, f in self._followed.items() if i in wanted}
        rows = []
        for run_id in wanted:
            if run_id in self._followed:
                rows += self._followed[run_id].news()
            else:
                try:
                    followed = _Followed(self._index.store.get(run_id))
                except KeyError:
                    continue  # deleted, or not created yet
                self._followed[run_id] = followed
                rows += followed.position()
        return rows + runs

    def _run_changes(self) -> list[dict[str, Any]]:
        first, full = self._ticks == 0, self._ticks % SCAN_EVERY == 0
        self._ticks += 1
        if full:
            entries = self._index.scan()
        else:
            entries = {i: e for i in self._followed if (e := self._index.look(i))}
        messages: list[dict[str, Any]] = []
        for run_id, (version, info) in entries.items():
            if self._sent.get(run_id) != version:
                self._sent[run_id] = version
                if not first or info["status"] not in FINAL or time.time_ns() - version[0] < JUST_NOW:
                    messages.append({"type": "run", "info": info})
        if full:
            for run_id in self._sent.keys() - entries.keys():
                del self._sent[run_id]
                self._followed.pop(run_id, None)
                messages.append({"type": "removed", "id": run_id})
        return messages
