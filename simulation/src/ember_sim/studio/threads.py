"""One core for the server, all of them for its jobs.

What the server computes while somebody edits a rocket are small matrices, on which a pool of
threads gains nothing. On a computer that is busy training it loses a lot: threads waiting for
each other to get a core turn 50 ms into seconds.
"""

from __future__ import annotations

import os

#: OpenMP (torch) and OpenBLAS (numpy) read these once, when they are loaded.
_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_ours: set[str] = set()


def use_one_core() -> None:
    """Call it before numpy or torch is imported. What the user has set is respected."""
    for name in _VARIABLES:
        if name not in os.environ:
            os.environ[name] = "1"
            _ours.add(name)


def environment_for_jobs() -> dict[str, str]:
    """The environment as the user made it."""
    return {name: value for name, value in os.environ.items() if name not in _ours}
