"""Files that several processes read and write at the same moment."""

from __future__ import annotations

import os
import time
from pathlib import Path

_WAITS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)      # s, about as long as anybody takes to read a file of ours


def replace_file(source: str | Path, target: str | Path) -> None:
    """Give a finished file the name under which others look for it, in one step, so that nobody sees half of it.

    Windows refuses that while anybody has the old file open, if only to read it. It takes another moment then.
    """
    for wait in _WAITS if os.name == "nt" else ():
        try:
            return os.replace(source, target)
        except PermissionError:
            time.sleep(wait)
    os.replace(source, target)
