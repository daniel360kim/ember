"""Loading the physics, most of which is loading torch."""

from __future__ import annotations

import gc
import sys
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def loading() -> Iterator[None]:
    """For the first import of torch and whatever else a process makes once and keeps.

    The garbage collector does not run meanwhile and will never look at the results. There is nothing for it among these
    half a million objects, but it would go through them again and again during the import, and once more when the process
    ends. If torch has been loaded before, nothing is different.
    """
    if "torch" in sys.modules or not gc.isenabled():
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.freeze()
