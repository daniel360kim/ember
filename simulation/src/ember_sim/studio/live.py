"""Following run directories.

Everything about a run is in its files, and jobs may be started from a terminal, so the
server learns what changed by looking. That is cheap: one ``stat`` per file, and only what
was appended is read. It looks more often while a run is young, because a flight may take no
longer than the usual pause between two looks and somebody is waiting for it.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, NamedTuple

from ..files import read_file
from ..runs import FINAL, Run, RunStore

TICK = 0.25                # s between looks at runs that are unfinished or open in a browser
QUICK_TICK = 0.04          # s, while one of the unfinished is young
YOUNG = 10.0               # s
SCAN_EVERY = 1.0           # s between looks at all the others
JUST_NOW = 10_000_000_000  # ns

# What RunStore.create writes for every run; a run.json without it belongs to something else.
_FIELDS = {"id", "kind", "name", "status", "created", "progress"}


class Entry(NamedTuple):
    version: tuple[int, int, int]
    info: dict[str, Any]


def _age(info: dict[str, Any]) -> float:
    """Seconds since a run was created, infinite if its file does not say so in a way that can be understood."""
    try:
        return abs((datetime.now(timezone.utc) - datetime.fromisoformat(info["created"])).total_seconds())
    except (TypeError, ValueError):
        return math.inf


class RunIndex:
    """What every run.json says, read again only when it has changed."""

    def __init__(self, store: RunStore):
        self.store = store
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()
        self._listeners: list[Callable[[], None]] = []

    def scan(self) -> dict[str, Entry]:
        """All runs, newest first."""
        try:
            names = sorted(os.listdir(self.store.root), reverse=True)
        except FileNotFoundError:
            names = []
        with self._lock:
            self._entries = {name: entry for name in names if (entry := self._read(name))}
            return dict(self._entries)      # new runs are added to ours while others go through theirs

    def look(self, run_id: str) -> Entry | None:
        """One run, without a scan."""
        with self._lock:
            entry = self._read(run_id)
            if entry:
                self._entries[run_id] = entry
            return entry

    def unfinished(self) -> dict[str, dict[str, Any]]:
        """What was last known about the runs that had not ended then."""
        with self._lock:
            return {run_id: entry.info for run_id, entry in self._entries.items() if entry.info["status"] not in FINAL}

    def announce(self, run_id: str) -> None:
        """Let everybody who listens know of a new run now, and not at the next scan."""
        self.look(run_id)
        for tell in list(self._listeners):
            tell()

    @property
    def watched(self) -> bool:
        """Whether somebody has a page of the Studio open."""
        return bool(self._listeners)

    @contextmanager
    def listening(self, tell: Callable[[], None]) -> Iterator[None]:
        """``tell`` is called for every announcement, in whichever thread makes it."""
        self._listeners.append(tell)
        try:
            yield
        finally:
            self._listeners.remove(tell)

    def _read(self, run_id: str) -> Entry | None:
        path = self.store.root / run_id / "run.json"
        try:
            s = path.stat()
            version = s.st_mtime_ns, s.st_ino, s.st_size
            known = self._entries.get(run_id)
            if known and known.version == version:
                return known
            info = json.loads(read_file(path))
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
        self._unfinished: set[str] = set()  # as far as the browser has been told
        self._scanned = -math.inf

    def subscribe(self, run_ids: Iterable[str]) -> None:
        """Replace the previous subscription. Safe while ``poll`` runs in another thread."""
        self._wanted = frozenset(run_ids)

    def poll(self) -> list[dict[str, Any]]:
        """What happened since the last call. Reads files; meant to be called again after ``pause`` seconds."""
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

    def pause(self) -> float:
        """How long nothing is likely to be missed, s."""
        return QUICK_TICK if any(_age(info) < YOUNG for info in self._index.unfinished().values()) else TICK

    def _run_changes(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        first, full = self._scanned == -math.inf, now - self._scanned >= SCAN_EVERY
        if full:
            self._scanned = now
            entries = self._index.scan()
        else:
            entries = {i: e for i in {*self._followed, *self._unfinished, *self._index.unfinished()} if (e := self._index.look(i))}
        messages: list[dict[str, Any]] = []
        for run_id, (version, info) in entries.items():
            if self._sent.get(run_id) != version:
                self._sent[run_id] = version
                (self._unfinished.discard if info["status"] in FINAL else self._unfinished.add)(run_id)
                if not first or info["status"] not in FINAL or time.time_ns() - version[0] < JUST_NOW:
                    messages.append({"type": "run", "info": info})
        if full:
            for run_id in self._sent.keys() - entries.keys():
                del self._sent[run_id]
                self._unfinished.discard(run_id)
                self._followed.pop(run_id, None)
                messages.append({"type": "removed", "id": run_id})
        return messages
