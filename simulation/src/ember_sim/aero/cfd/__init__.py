"""Built-in flow solvers on Cartesian grids, for any closed shape: fidelity level 2 of the aerodynamics."""

from .problem import CfdCase
from .run import CfdProgress, cfd_database, run_cfd

__all__ = ["CfdCase", "CfdProgress", "cfd_database", "run_cfd"]
