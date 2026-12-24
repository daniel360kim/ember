"""Controllers that are kept: tuned for a vehicle, to be flown and compared."""

from __future__ import annotations

from ...spec import SavedController
from ..documents import document_router

router = document_router("/controllers", "controllers", SavedController, {
    "controller": lambda saved: saved.controller.model_dump(mode="json"),
    "estimator": lambda saved: saved.estimator and saved.estimator.model_dump(mode="json"),
})
