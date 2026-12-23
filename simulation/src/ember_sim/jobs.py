"""Long computations as run directories.

A job is a run directory plus the function registered for its kind. The Studio starts
``python -m ember_sim.jobs RUN_DIR`` in a subprocess; the CLI calls :func:`execute` in
process. Either way progress, results and failures end up in the same files.
"""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping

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
        summary: dict[str, Any] = getattr(importlib.import_module(module), func)(run) or {}
    except BaseException as e:
        run.file("artifacts", "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.fail(e if str(e) else type(e).__name__)
        raise
    run.finish(summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m ember_sim.jobs RUN_DIR", file=sys.stderr)
        return 2
    path = Path(args[0]).resolve()
    try:
        execute(RunStore(path.parent).get(path.name))
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
