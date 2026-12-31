"""EMB1, the binary message of Ember Studio: a JSON header and named arrays, which the browser reads without copying.

::

    bytes 0-3   "EMB1"
    bytes 4-7   uint32 little-endian, length H of the header
    next H      UTF-8 JSON, padded with spaces so that the arrays start 8-byte aligned
    rest        raw little-endian arrays, each 8-byte aligned; ``arrays`` in the header says where
"""

from __future__ import annotations

import json
import struct
from typing import Any, Mapping

import numpy as np

MEDIA_TYPE = "application/x-ember"


def encode(header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> bytes:
    index, chunks, offset = {}, [], 0
    for name, values in arrays.items():
        kind = "f8" if values.dtype == np.float64 else "f4"
        raw = values.astype("<" + kind, copy=False).tobytes()
        raw += b"\0" * (-len(raw) % 8)
        index[name] = {"dtype": kind, "shape": list(values.shape), "offset": offset}
        chunks.append(raw)
        offset += len(raw)
    text = json.dumps({**header, "arrays": index}, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 8)
    return b"".join([b"EMB1", struct.pack("<I", len(text)), text, *chunks])


def table(header: Mapping[str, Any], columns: Mapping[str, np.ndarray]) -> bytes:
    """Columns over time: the time exact, everything else in the precision that a picture needs."""
    return encode(header, {name: values.astype(np.float64 if name == "t" else np.float32, copy=False) for name, values in columns.items()})
