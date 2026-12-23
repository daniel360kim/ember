"""The API, one module per section of docs/studio-api.md.

Every module in this package defines ``router`` with paths relative to ``/api``. They are
found by listing the package, so a new section only needs a new file.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Iterator

from fastapi import APIRouter


def routers() -> Iterator[APIRouter]:
    for module in pkgutil.iter_modules(__path__):
        yield importlib.import_module(f"{__name__}.{module.name}").router
