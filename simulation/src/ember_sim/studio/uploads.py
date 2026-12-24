"""Files sent by the browser."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from fastapi import UploadFile

from .configs import BOUNDLESS, ConfigError, reason


@contextmanager
def stored(upload: UploadFile, suffixes: Sequence[str], *, limit: int | None = None) -> Iterator[Path]:
    """The upload as a temporary file, for readers that want a path.

    It keeps its name as far as that is harmless, because readers derive titles from it.

    Args:
        limit: bytes, for readers that would take much time and memory for a file as large as the server accepts.
    """
    name = re.split(r"[/\\]", upload.filename or "")[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in suffixes:
        raise ConfigError(f"{name or 'this file'} cannot be read here; accepted are {', '.join(suffixes)}")
    if limit is not None and (upload.size or 0) > limit:
        raise ConfigError(f"{name} is larger than {limit // 10**6} MB, far more than such a file can need")
    stem = re.sub(r"[^\w .()+-]", "_", Path(name).stem).strip(". ") or "upload"
    with tempfile.TemporaryDirectory(prefix="ember-") as folder:
        path = Path(folder) / f"{stem[:100]}{suffix}"
        with open(path, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        try:
            yield path
        except ConfigError as e:  # where it was stored means nothing to whoever sent it
            raise ConfigError(e.detail.replace(folder + os.sep, ""), e.errors) from None
        except BOUNDLESS as e:
            raise ConfigError(f"{path.name} cannot be read: {reason(e)}") from None
