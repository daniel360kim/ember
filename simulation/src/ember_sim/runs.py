"""Run directories: the one place where results live.

Training, flights, Monte Carlo batches, CFD, tuning and calibration all write a run. The
Studio and the CLI only ever look at these files, so a training job started from a
terminal shows up live in the browser and nothing is lost when the server restarts.

::

    runs/<id>/
        run.json        status, kind, name, name of the vehicle, times, pid, progress, summary, versions
        config.yaml     the resolved spec that reproduces the run
        metrics.jsonl   one JSON object per iteration
        log.jsonl       {"time", "level", "text"}
        checkpoints/    *.pt
        rollouts/       <iteration>.npz  (Snapshot)
        artifacts/      anything else; readers rely on these names:
            flights/<n>.npz   sim.result.Flight, 0 is the nominal one
            flights.json      {"flights": [summary, ...], "statistics": {...}}
            flow/<n>.npz      aero.solution.FlowSolution
            flow.json         [one object per condition, solved or not]
            database.json     aero.database.AeroDatabase
            output.txt        what a subprocess printed
        STOP            exists when someone asked the job to stop
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import platform
import re
import runpy
import secrets
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping

import numpy as np
import yaml

from .files import read_file, replace_file

Status = Literal["queued", "running", "stopping", "done", "stopped", "failed"]
FINAL = ("done", "stopped", "failed")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")

# A configuration is written once and read several times on the way to a flight. libyaml takes a tenth of the time.
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_safe(v: Any) -> Any:
    """Plain JSON values: numpy and torch to Python, non-finite floats to None."""
    if hasattr(v, "item") and getattr(v, "ndim", 0) == 0:
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.ndarray) or hasattr(v, "tolist"):
        return json_safe(v.tolist())
    if isinstance(v, Mapping):
        return {str(k): json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    return str(v) if isinstance(v, Path) else v


def _write_atomic(path: Path, text: str) -> None:
    """Readers (the Studio) never see a half-written file."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    replace_file(tmp, path)


@contextlib.contextmanager
def _locked(path: Path, patience: float = 5.0) -> Iterator[None]:
    """Exclusive access among processes and threads, by creating a lock file.

    A job and the Studio may change ``run.json`` at the same moment; without this a rename in
    the browser could undo the job's final status. A lock left behind by a killed process is
    removed when it is ``patience`` seconds old, far longer than anyone holds it.
    """
    lock = path.with_name(f".{path.name}.lock")
    begun = time.monotonic()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            with contextlib.suppress(OSError):              # released in the meantime
                if time.time() - lock.stat().st_mtime > patience:
                    lock.unlink()
        except PermissionError:     # what Windows says of a lock that is just being released, but also of a folder that cannot be written
            if os.name != "nt" or time.monotonic() - begun > patience:
                raise
        time.sleep(0.005)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _vehicle_name(config: Mapping[str, Any]) -> str | None:
    """Of the vehicle in a configuration, which is either there in full or the name of a file."""
    vehicle = config.get("vehicle")
    return vehicle.get("name") if isinstance(vehicle, Mapping) else vehicle and Path(vehicle).stem


def _git_info(folder: Path = Path(__file__).parent) -> dict[str, Any]:
    """Which version of the source code this is; empty if it does not come from a repository."""
    try:
        status = subprocess.run(["git", "status", "--porcelain=v2", "--branch", "-uno"], cwd=folder, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    lines = status.splitlines()
    facts = dict(line.removeprefix("# branch.").split(" ", 1) for line in lines if line.startswith("# branch."))
    return {"commit": facts["oid"], "branch": facts["head"], "dirty": any(not line.startswith("#") for line in lines)}


def _torch_version() -> str:
    """Read from its file, because to load torch takes seconds in which nobody would know that a run has been made."""
    folder = Path(importlib.util.find_spec("torch").origin).parent
    return runpy.run_path(str(folder / "version.py"))["__version__"]


class Run:
    """One run directory. Open an existing one with :meth:`RunStore.get`."""

    def __init__(self, path: Path):
        self.path = path
        self.id = path.name
        self._started = time.monotonic()

    # -- metadata -----------------------------------------------------------------

    @property
    def info(self) -> dict[str, Any]:
        return json.loads(read_file(self.path / "run.json"))

    def update(self, **fields: Any) -> dict[str, Any]:
        with _locked(self.path / "run.json"):
            info = {**self.info, **json_safe(fields), "updated": _now()}
            _write_atomic(self.path / "run.json", json.dumps(info, indent=1))
        return info

    @property
    def config(self) -> dict[str, Any]:
        return yaml.load((self.path / "config.yaml").read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}

    def start(self) -> None:
        self._started = time.monotonic()
        self.update(status="running", started=_now(), pid=os.getpid(), host=platform.node())

    def progress(self, fraction: float, text: str = "") -> None:
        """How much of the work is done, from 0 to 1. It stays once somebody has asked to stop: what follows is not the work any more but its end."""
        done = {} if self.should_stop() else {"progress": round(min(max(fraction, 0.0), 1.0), 4)}
        self.update(**done, progress_text=text)

    def finish(self, summary: Mapping[str, Any] | None = None) -> None:
        ending = {"status": "stopped"} if self.should_stop() else {"status": "done", "progress": 1.0}
        self.update(**ending, ended=_now(), summary=dict(summary or {}))

    def fail(self, error: BaseException | str) -> None:
        self.message(str(error), "error")
        self.update(status="failed", ended=_now(), error=str(error))

    # -- streams ------------------------------------------------------------------

    def log(self, **metrics: Any) -> None:
        """Append one metrics row. ``iteration`` is the usual x axis."""
        row = {"wall_time": round(time.monotonic() - self._started, 3), **json_safe(metrics)}
        with open(self.path / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def message(self, text: str, level: str = "info") -> None:
        with open(self.path / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": _now(), "level": level, "text": text}) + "\n")

    def metrics(self, since: int = 0) -> list[dict[str, Any]]:
        return self._read_jsonl("metrics.jsonl", since)

    def messages(self, since: int = 0) -> list[dict[str, Any]]:
        return self._read_jsonl("log.jsonl", since)

    def _read_jsonl(self, name: str, since: int) -> list[dict[str, Any]]:
        p = self.path / name
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8").split("\n")
        # The last element is empty, or a line still being written.
        return [json.loads(line) for line in lines[since:-1] if line]

    # -- cooperation --------------------------------------------------------------

    def request_stop(self) -> None:
        (self.path / "STOP").touch()
        if self.info["status"] in ("queued", "running"):
            self.update(status="stopping")

    def should_stop(self) -> bool:
        """Jobs poll this between iterations and finish cleanly."""
        return (self.path / "STOP").exists()

    # -- files --------------------------------------------------------------------

    def file(self, *parts: str) -> Path:
        """Path inside the run, creating the folder it lives in."""
        p = self.path.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_json(self, name: str, content: Any) -> None:
        """Leave a result in ``artifacts/<name>``, in one step because the Studio may be reading."""
        _write_atomic(self.file("artifacts", name), json.dumps(json_safe(content)))

    def checkpoints(self) -> list[str]:
        d = self.path / "checkpoints"
        return sorted(p.name for p in d.glob("*.pt")) if d.exists() else []

    def snapshots(self) -> list[int]:
        d = self.path / "rollouts"
        return sorted(int(p.stem) for p in d.glob("*.npz")) if d.exists() else []


class RunStore:
    """All runs under one folder: argument, ``$EMBER_RUNS``, or ``./runs``."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("EMBER_RUNS") or "runs").expanduser().resolve()

    def create(self, kind: str, name: str, config: Any, *, summary: Mapping[str, Any] | None = None) -> Run:
        """``config`` is a Spec or a plain mapping; it is stored in full as YAML."""
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or kind
        run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{slug}-{secrets.token_hex(2)}"
        path = self.root / run_id
        path.mkdir(parents=True)
        plain = config.model_dump(mode="json", by_alias=True) if hasattr(config, "model_dump") else json_safe(config)
        (path / "config.yaml").write_text(yaml.dump(plain, Dumper=_YAML_DUMPER, sort_keys=False, allow_unicode=True), encoding="utf-8")
        info = {
            "id": run_id, "kind": kind, "name": name, "vehicle": _vehicle_name(plain), "status": "queued", "created": _now(), "progress": 0.0,
            "summary": json_safe(dict(summary or {})), "git": _git_info(),
            "versions": {"python": platform.python_version(), "torch": _torch_version(), "platform": platform.platform()},
        }
        _write_atomic(path / "run.json", json.dumps(info, indent=1))
        return Run(path)

    def get(self, run_id: str) -> Run:
        # Ids arrive from URLs: accept only names we could have generated.
        path = self.root / run_id
        if not _ID.match(run_id) or not (path / "run.json").is_file():
            raise KeyError(f"no run {run_id!r} in {self.root}")
        return Run(path)

    def __iter__(self) -> Iterator[Run]:
        if self.root.is_dir():
            for p in sorted(self.root.iterdir(), reverse=True):
                if (p / "run.json").is_file():
                    yield Run(p)

    def delete(self, run_id: str) -> None:
        run = self.get(run_id)
        if run.info["status"] not in FINAL:
            raise ValueError(f"run {run_id} is still {run.info['status']}; stop it first")
        shutil.rmtree(run.path)


@dataclass
class Snapshot:
    """Trajectories of N rockets on a common clock, small enough to stream to the gym view."""

    time: np.ndarray            # (T,) s
    position: np.ndarray        # (T, N, 3) m, ENU
    quaternion: np.ndarray      # (T, N, 4) scalar-last
    gimbal: np.ndarray          # (T, N, 2) rad
    thrust: np.ndarray          # (T, N) N
    alive: np.ndarray           # (T, N) bool, false once an episode has ended
    outcome: np.ndarray         # (N,) int: 0 failed, 1 succeeded, 2 ran out of time
    channels: dict[str, np.ndarray] = field(default_factory=dict)  # (T, N) each, e.g. tilt, reward
    meta: dict[str, Any] = field(default_factory=dict)

    _ARRAYS = ("time", "position", "quaternion", "gimbal", "thrust", "alive", "outcome")

    def save(self, path: str | Path) -> None:
        a = {k: np.asarray(getattr(self, k), np.float32 if k not in ("alive", "outcome") else np.uint8) for k in self._ARRAYS}
        a.update({f"c_{k}": np.asarray(v, np.float32) for k, v in self.channels.items()})
        np.savez_compressed(path, meta=json.dumps(json_safe(self.meta)), **a)

    @classmethod
    def load(cls, path: str | Path) -> "Snapshot":
        with np.load(path, allow_pickle=False) as z:
            return cls(**{k: z[k] for k in cls._ARRAYS}, channels={k[2:]: z[k] for k in z.files if k.startswith("c_")}, meta=json.loads(str(z["meta"])))
