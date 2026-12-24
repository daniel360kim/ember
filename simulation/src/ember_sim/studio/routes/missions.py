"""Mission files: flights and Monte Carlo batches that are kept to be flown again."""

from __future__ import annotations

from ...spec import MissionSpec
from ..documents import document_router

router = document_router("/missions", "missions", MissionSpec, {"flights": lambda mission: mission.flights})
