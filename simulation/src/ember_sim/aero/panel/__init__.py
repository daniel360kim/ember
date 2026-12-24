"""Subsonic panel method on the actual shape: fidelity level 1 of the aerodynamics."""

from .database import panel_database
from .solve import crossflow_slice, panel_solve
from .system import PanelSystem, require_covered

__all__ = ["PanelSystem", "crossflow_slice", "panel_database", "panel_solve", "require_covered"]
