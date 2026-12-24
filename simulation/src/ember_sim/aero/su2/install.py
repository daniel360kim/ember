"""Finding an SU2 installation."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

VARIABLE = "EMBER_SU2"
_PROGRAM = "SU2_CFD"
_HOMES = ("miniconda3", "anaconda3", "miniforge3", "mambaforge", "micromamba", ".conda", ".local/share/mamba")

INSTRUCTIONS = (
    "SU2 was not found. Install it with\n"
    "    conda create -n su2 -c conda-forge su2\n"
    f"and either activate that environment or set {VARIABLE} to the SU2_CFD program or the folder it is in. "
    "Other builds are at https://su2code.github.io/download.html"
)


class Su2NotFound(RuntimeError):
    """There is no SU2 on this machine; the message says how to get it."""

    def __init__(self, message: str = INSTRUCTIONS):
        super().__init__(message)


@dataclass(frozen=True)
class Su2Installation:
    solver: Path                # SU2_CFD
    launcher: Path | None       # mpiexec of the same installation, if there is one

    def command(self, config: str, ranks: int = 1) -> list[str]:
        """Command line that runs ``config``. With several ranks every one appends its process id to the file ``pids``."""
        if ranks <= 1:
            return [str(self.solver), config]
        if self.launcher is None:
            raise Su2NotFound(f"running SU2 on {ranks} ranks needs mpiexec, which is not next to {self.solver} or on the PATH; use ranks=1 or install MPI")
        return [str(self.launcher), "-n", str(ranks), "sh", "-c", 'echo $$ >> pids; exec "$0" "$1"', str(self.solver), config]


def find_su2() -> Su2Installation:
    """Locate SU2.

    Looks at the environment variable ``EMBER_SU2`` (the program, its folder or the root of a conda
    environment), at ``SU2_RUN``, which SU2's own scripts use, on the ``PATH``, and in the usual places
    of conda environments. Raises :class:`Su2NotFound` with instructions.
    """
    chosen = os.environ.get(VARIABLE)
    if chosen:
        found = _in_folder(Path(chosen).expanduser())
        if found is None:
            raise Su2NotFound(f"{VARIABLE} is set to {chosen!r}, but there is no {_PROGRAM} program there")
        return found
    on_path = shutil.which(_PROGRAM)
    candidates = [Path(on_path)] if on_path else []
    candidates += [Path(os.environ[v]) for v in ("SU2_RUN", "CONDA_PREFIX") if os.environ.get(v)]
    roots = [Path.home() / h for h in _HOMES] + [Path("/opt")]
    for root in roots:
        for pattern in ("bin", "envs/*/bin", "*/bin", "*/*/bin", "*/envs/*/bin"):
            candidates += sorted(root.glob(f"{pattern}/{_PROGRAM}*"))
    for place in candidates:
        found = _in_folder(place)
        if found is not None:
            return found
    raise Su2NotFound


def _in_folder(place: Path) -> Su2Installation | None:
    """The installation at a program, its folder or the folder above."""
    folders = [place.parent] if place.is_file() else [place, place / "bin"]
    for folder in folders:
        solver = shutil.which(_PROGRAM, path=str(folder))
        if solver:
            launcher = next((p for name in ("mpiexec", "mpirun") for path in (str(folder), None) if (p := shutil.which(name, path=path))), None)
            return Su2Installation(Path(solver), Path(launcher) if launcher else None)
    return None
