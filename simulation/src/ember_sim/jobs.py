"""Long computations as run directories.

A job is a run directory plus the function registered for its kind. The Studio starts
``python -m ember_sim.jobs RUN_DIR`` in a subprocess; the CLI calls :func:`execute` in
process. Either way progress, results and failures end up in the same files.

With ``--wait`` in place of the directory the process gets everything ready for a flight and
is told about its run later; see ``studio/spare.py``.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from contextlib import suppress
from pathlib import Path
from typing import Any, Mapping

from .loading import loading
from .runs import Run, RunStore
from .spec import AeroRunSpec, CalibrationSpec, EvaluationSpec, MissionSpec, OptimizationSpec, TrainingSpec, TuneSpec
from .spec.base import Spec

#: kind -> (config schema, "module:function"); the function takes a Run and returns its summary
JOBS: dict[str, tuple[type[Spec], str]] = {
    "flight": (MissionSpec, "ember_sim.sim.mission:run_job"),
    "train": (TrainingSpec, "ember_sim.learn.train:run_job"),
    "aero": (AeroRunSpec, "ember_sim.aero.run:run_job"),
    "evaluate": (EvaluationSpec, "ember_sim.control.evaluate:run_job"),
    "tune": (TuneSpec, "ember_sim.control.tune:run_job"),
    "calibrate": (CalibrationSpec, "ember_sim.sysid.calibrate:run_job"),
    "optimize": (OptimizationSpec, "ember_sim.optimize.design:run_job"),
}


def job_config(kind: str, data: Mapping[str, Any]) -> Spec:
    try:
        return JOBS[kind][0].model_validate(data)
    except KeyError:
        raise ValueError(f"unknown job kind {kind!r}; known: {', '.join(JOBS)}") from None


def create_job(store: RunStore, kind: str, config: Spec | Mapping[str, Any]) -> Run:
    """Validate the configuration and create the run directory, without starting it."""
    spec = config if isinstance(config, Spec) else job_config(kind, config)
    return store.create(kind, getattr(spec, "name", kind), spec)


def execute(run: Run) -> dict[str, Any]:
    """Run the job in this process. Failures are recorded in the run and re-raised."""
    module, func = JOBS[run.info["kind"]][1].split(":")
    run.start()
    try:
        with loading():
            job = getattr(importlib.import_module(module), func)
        summary: dict[str, Any] = job(run) or {}
    except BaseException as e:
        run.file("artifacts", "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.fail(e if str(e) else type(e).__name__)
        raise
    run.finish(summary)
    return summary


def _wait_for_a_run() -> str | None:
    """Get ready for a flight, the job that people wait for, until a line on the standard input names the run and the file for its output.

    None if the input ends without one: whoever started this process has ended, or does not need it any more.
    """
    with suppress(Exception), loading():        # what is broken here will be reported by the first job that needs it
        module = importlib.import_module(JOBS["flight"][1].split(":")[0])
        getattr(module, "prepare", lambda: None)()
    line = sys.stdin.buffer.readline()
    if not line.endswith(b"\n"):
        return None
    run, output = json.loads(line)
    _print_to(output)
    return run


def _print_to(path: str) -> None:
    """From now on, and with what it has said before, this process writes to a file. It reads nothing more."""
    early = b""
    with suppress(OSError):         # only a file can be read back
        os.lseek(1, 0, os.SEEK_SET)
        early = os.read(1, os.fstat(1).st_size)
    with open(path, "wb", buffering=0) as output, open(os.devnull, "rb") as nothing:
        output.write(early)
        os.dup2(output.fileno(), 1)
        os.dup2(output.fileno(), 2)
        os.dup2(nothing.fileno(), 0)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m ember_sim.jobs RUN_DIR | --wait", file=sys.stderr)
        return 2
    folder = _wait_for_a_run() if args[0] == "--wait" else args[0]
    if folder is None:
        return 0
    path = Path(folder).resolve()
    try:
        execute(RunStore(path.parent).get(path.name))
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
