"""One solved flow, from any solver, in a form the Studio can draw and the database can use."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..geometry.model import TriMesh
from ..runs import json_safe
from .database import AeroPoint

_COEFFICIENTS = ("ca", "cn", "cm", "cy", "cl", "cs")


@dataclass
class FieldSlice:
    """Flow quantities on a planar grid: point (i, j) is ``origin + i du + j dv``."""

    name: str                    # fields use common names: "speed" and "velocity" over free stream, "mach", "cp", "vorticity"
    origin: np.ndarray           # (3,) m, body frame
    du: np.ndarray               # (3,) m per column
    dv: np.ndarray               # (3,) m per row
    fields: dict[str, np.ndarray]  # name -> (nj, ni) or (nj, ni, 3); NaN inside the body


@dataclass
class FlowSolution:
    source: str
    mach: float
    alpha: float
    ca: float
    cn: float
    cm: float
    phi: float = 0.0
    cy: float = 0.0
    cl: float = 0.0
    cs: float = 0.0
    reynolds: float | None = None
    ca_parts: dict[str, float] = field(default_factory=dict)   # "pressure", "friction", "base", "edges" of fins thinner than 4 cells
    mesh: TriMesh | None = None
    cp: np.ndarray | None = None                                 # (faces,) pressure coefficient
    slices: list[FieldSlice] = field(default_factory=list)
    history: dict[str, np.ndarray] = field(default_factory=dict)  # convergence, equal lengths
    info: dict = field(default_factory=dict)                      # grid size, seconds, converged, warnings, notes, estimated: parts of ca from elsewhere

    def point(self) -> AeroPoint:
        return AeroPoint(self.mach, self.alpha, self.ca, self.cn, self.cm, self.phi, self.cy, self.cl, self.cs, self.reynolds,
                         source=self.source, meta={k: v for k, v in self.info.items() if isinstance(v, (int, float, str, bool))})

    def save(self, path: str | Path) -> None:
        arrays: dict[str, np.ndarray] = {}
        if self.mesh is not None:
            arrays["mesh_v"], arrays["mesh_f"] = self.mesh.vertices.astype(np.float32), self.mesh.faces.astype(np.int32)
        if self.cp is not None:
            arrays["cp"] = np.asarray(self.cp, np.float32)
        head = {k: getattr(self, k) for k in ("source", "mach", "alpha", "phi", *_COEFFICIENTS, "reynolds", "ca_parts", "info")}
        head["groups"] = self.mesh.groups if self.mesh is not None else {}
        head["slices"] = []
        for i, s in enumerate(self.slices):
            head["slices"].append({"name": s.name, "fields": list(s.fields)})
            arrays[f"s{i}_frame"] = np.stack([s.origin, s.du, s.dv]).astype(np.float64)
            for k, v in s.fields.items():
                arrays[f"s{i}_{k}"] = np.asarray(v, np.float32)
        for k, v in self.history.items():
            arrays[f"h_{k}"] = np.asarray(v, np.float64)
        np.savez_compressed(path, head=json.dumps(json_safe(head)), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "FlowSolution":
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            head.update({k: np.nan for k in _COEFFICIENTS if head[k] is None})
            groups = {k: tuple(v) for k, v in head.pop("groups").items()}
            slices = []
            for i, s in enumerate(head.pop("slices")):
                o, du, dv = z[f"s{i}_frame"]
                slices.append(FieldSlice(s["name"], o, du, dv, {k: z[f"s{i}_{k}"] for k in s["fields"]}))
            mesh = TriMesh(z["mesh_v"], z["mesh_f"], groups) if "mesh_v" in z else None
            hist = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
            return cls(**head, mesh=mesh, cp=z["cp"] if "cp" in z else None, slices=slices, history=hist)
