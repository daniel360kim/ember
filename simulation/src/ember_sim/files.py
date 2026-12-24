"""Files that several processes read and write at the same moment.

A finished file takes the name under which others look for it in one step, so nobody ever sees half of one.
Windows is less obliging than other systems: it refuses that step while somebody has the old file open, if
only to read it, and refuses to open a file during that step. Both take another moment then.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, TypeVar

_WAITS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)      # s, about as long as anybody takes with a file of ours
_T = TypeVar("_T")


def replace_file(source: str | Path, target: str | Path) -> None:
    _patiently(lambda: os.replace(source, target))


def add_file(source: str | Path, target: str | Path) -> None:
    """The same for a file whose name says what is in it. If somebody was faster and uses it already, it stays: it is as good."""
    try:
        replace_file(source, target)
    except PermissionError:
        if not Path(target).exists():
            raise


def read_file(path: str | Path) -> bytes:
    return _patiently(Path(path).read_bytes)


def _patiently(action: Callable[[], _T]) -> _T:
    for wait in _WAITS if os.name == "nt" else ():
        try:
            return action()
        except PermissionError:
            time.sleep(wait)
    return action()
