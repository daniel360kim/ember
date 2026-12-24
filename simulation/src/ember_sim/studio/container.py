"""EMB1: a JSON header and named arrays in one binary message.

::

    bytes 0-3   "EMB1"
    bytes 4-7   uint32 little-endian, length H of the header
    next H      UTF-8 JSON, padded with spaces so that the payload starts 8-byte aligned
    rest        raw little-endian arrays

The header is free-form apart from ``arrays``, which maps each name to its dtype, shape and
offset from the start of the payload. Offsets are 8-byte aligned, so a browser can lay typed
arrays over the received buffer without copying.

The functions at the end fix the array names of each kind of message.
"""

from __future__ import annotations

import json
import math
import struct
from typing import TYPE_CHECKING, Any, Iterable, Mapping

import numpy as np

from ..runs import json_safe

if TYPE_CHECKING:
    from ..aero.solution import FieldSlice, FlowSolution
    from ..geometry.model import TriMesh
    from ..runs import Snapshot
    from ..sim.result import Flight

MEDIA_TYPE = "application/x-ember"
MAGIC = b"EMB1"
DTYPES = ("f4", "f8", "i4", "u4", "u1")

#: Grid points of one flow slice sent to the browser. More than a screen has pixels; a fine
#: CFD grid is thinned to stay below it.
MAX_SLICE_POINTS = 1_000_000


def encode(header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> bytes:
    index: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, values in arrays.items():
        a = np.asarray(values)
        dtype = a.dtype.str[1:]
        if dtype not in DTYPES:
            raise TypeError(f"array {name!r} has dtype {a.dtype}; convert it to one of {', '.join(DTYPES)}")
        raw = a.astype("<" + dtype, copy=False).tobytes()
        index[name] = {"dtype": dtype, "shape": list(a.shape), "offset": offset}
        chunks += [raw, b"\0" * (-len(raw) % 8)]
        offset += len(raw) + len(chunks[-1])
    text = json.dumps(json_safe({**header, "arrays": index}), ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 8)
    return b"".join([MAGIC, struct.pack("<I", len(text)), text, *chunks])


def decode(message: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if message[:4] != MAGIC:
        raise ValueError("not an EMB1 message")
    (length,) = struct.unpack_from("<I", message, 4)
    header = json.loads(message[8 : 8 + length])
    arrays = {}
    for name, a in header.pop("arrays").items():
        flat = np.frombuffer(message, "<" + a["dtype"], count=math.prod(a["shape"]), offset=8 + length + a["offset"])
        arrays[name] = flat.reshape(a["shape"])
    return header, arrays


def _f4(values: Any) -> np.ndarray:
    return np.asarray(values, np.float32)


def flight_message(flight: "Flight", channels: Iterable[str] | None = None, **more: Any) -> bytes:
    """Arrays ``time`` and one per channel. ``channels`` in the header names everything recorded,
    whether or not it was asked for; names that were not recorded are left out. The header also gets what else there is to say."""
    wanted = flight.data if channels is None else [c for c in channels if c in flight.data]
    header = {
        "events": [vars(e) for e in flight.events], "summary": flight.summary, "parameters": flight.parameters,
        "warnings": flight.warnings, "channels": list(flight.data), **more,
    }
    return encode(header, {"time": np.asarray(flight.time, np.float64), **{c: _f4(flight.data[c]) for c in wanted}})


def snapshot_message(snapshot: "Snapshot") -> bytes:
    """Arrays named like the fields of ``Snapshot`` and ``c_<name>`` for its channels. The header is its ``meta``."""
    arrays = {k: _f4(getattr(snapshot, k)) for k in ("time", "position", "quaternion", "gimbal", "thrust")}
    arrays.update({k: np.asarray(getattr(snapshot, k), np.uint8) for k in ("alive", "outcome")})
    arrays.update({f"c_{k}": _f4(v) for k, v in snapshot.channels.items()})
    return encode(snapshot.meta, arrays)


def mesh_message(meshes: Mapping[str, "TriMesh"], details: Mapping[str, Mapping[str, Any]]) -> bytes:
    """Arrays ``v0, f0, v1, f1, ...`` in the order of ``components`` in the header.

    ``details`` holds what the header says about each component besides its name.
    """
    arrays = {}
    for i, mesh in enumerate(meshes.values()):
        arrays[f"v{i}"], arrays[f"f{i}"] = _f4(mesh.vertices), np.asarray(mesh.faces, np.uint32)
    return encode({"components": [{"name": name, **details.get(name, {})} for name in meshes]}, arrays)


def flow_message(flow: "FlowSolution") -> bytes:
    """Arrays ``mesh_v``, ``mesh_f`` and ``cp`` (one per face) when there is a surface,
    ``s<i>_<field>`` for slice ``i``, and ``h_<name>`` for the convergence history."""
    header: dict[str, Any] = {
        k: getattr(flow, k) for k in ("source", "mach", "alpha", "ca", "cn", "cm", "phi", "cy", "cl", "reynolds", "ca_parts", "info")
    }
    arrays: dict[str, np.ndarray] = {}
    if flow.mesh is not None:
        header["groups"] = flow.mesh.groups
        arrays["mesh_v"], arrays["mesh_f"] = _f4(flow.mesh.vertices), np.asarray(flow.mesh.faces, np.uint32)
    if flow.cp is not None:
        arrays["cp"] = _f4(flow.cp)
    header["slices"] = []
    for i, s in enumerate(flow.slices):
        stride = _stride(s)
        header["slices"].append({"name": s.name, "origin": s.origin, "du": stride * np.asarray(s.du), "dv": stride * np.asarray(s.dv),
                                 "fields": list(s.fields), "stride": stride})
        arrays.update({f"s{i}_{k}": _f4(np.asarray(v)[::stride, ::stride]) for k, v in s.fields.items()})
    header["history"] = list(flow.history)
    arrays.update({f"h_{k}": _f4(v) for k, v in flow.history.items()})
    return encode(header, arrays)


def _stride(s: "FieldSlice") -> int:
    """Send every n-th row and column."""
    points = max((math.prod(np.shape(v)[:2]) for v in s.fields.values()), default=0)
    return max(1, math.ceil(math.sqrt(points / MAX_SLICE_POINTS)))
