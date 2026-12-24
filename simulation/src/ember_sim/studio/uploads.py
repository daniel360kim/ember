"""Files sent by the browser."""

from __future__ import annotations

import re
import shutil
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from fastapi import UploadFile

from .configs import ConfigError


@contextmanager
def stored(upload: UploadFile, suffixes: Sequence[str]) -> Iterator[Path]:
    """The upload as a temporary file, for readers that want a path.

    It keeps its name as far as that is harmless, because readers derive titles from it.
    """
    name = re.split(r"[/\\]", upload.filename or "")[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in suffixes:
        raise ConfigError(f"{name or 'this file'} cannot be read here; accepted are {', '.join(suffixes)}")
    stem = re.sub(r"[^\w .()+-]", "_", Path(name).stem).strip(". ") or "upload"
    with tempfile.TemporaryDirectory(prefix="ember-") as folder:
        path = Path(folder) / f"{stem[:100]}{suffix}"
        with open(path, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        try:
            yield path
        except ConfigError as e:  # where it was stored means nothing to whoever sent it
            raise ConfigError(e.detail.replace(folder + os.sep, ""), e.errors) from None
