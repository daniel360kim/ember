"""What several cases have in common: the mesh, its walls, and how to read a solution on it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np

from ...geometry.model import VehicleGeometry
from ..database import geometry_key
from ..solution import FieldSlice, FlowSolution
from .case import FreeStream, Su2Case, Su2Options
from .config import Reference, Wall
from .flowfield import body_skin, cut_at_plane, nodal_values, plane_slice, revolved_skin
from .meridian import BASE, STING, Layers, meridian_mesh, rounded_tips, wall_pieces, with_sting
from .meshfile import Mesh, MeshingError
from .output import read_breakdown, read_solution, read_version
from .space import SYMMETRY, space_mesh
from .surface import skin_surface, symmetric

_MESH_VERSION = 1       # raise it when the meshers change, so that stored meshes are not mixed with new ones
_BODY = "body"          # the whole vehicle as one boundary


@dataclass
class Problem:
    """A vehicle with a mesh around it."""

    g: VehicleGeometry
    options: Su2Options
    workdir: Path
    key: str                    # fingerprint of the mesh
    mesh: Mesh
    walls: list[Wall]
    reference: Reference

    #: coefficient of ``aero.database`` -> column of SU2's history, with a minus sign if it is the opposite
    columns: ClassVar[dict[str, str]] = {}
    #: coefficients that are not zero just because they are not computed
    unknown: ClassVar[tuple[str, ...]] = ()

    @property
    def mesh_file(self) -> Path:
        """The mesh as SU2 reads it."""
        return self.workdir / f"mesh-{self.key}.su2"

    @property
    def boundaries(self) -> list[str]:
        """All boundary names in that file."""
        return [w.marker for w in self.walls] + [m for m in self.mesh.markers if m not in self.mesh.titles]

    @property
    def skin(self) -> dict[str, np.ndarray]:
        """Edges or triangles of the vehicle's skin by segment or fin set."""
        faces: dict[str, list[np.ndarray]] = {}
        for marker, title in self.mesh.titles.items():
            if marker != STING:
                faces.setdefault(title, []).append(self.mesh.markers[marker][0])
        return {title: np.concatenate(f) for title, f in faces.items()}

    def solution(self, case: Su2Case, folder: Path, history: dict[str, np.ndarray], info: dict[str, Any]) -> FlowSolution:
        """Read what SU2 left in ``folder``."""
        solved = read_solution(folder / "restart.dat")
        values = nodal_values(solved, case)
        parts = self._drag(case, read_breakdown(folder / "forces_breakdown.dat"))
        mesh, cp = self._skin_pressure(case, values["cp"])
        last = {name: float(history[name][-1]) for name in self.columns if name != "ca"}
        return FlowSolution(
            source=case.source, mach=case.mach, alpha=case.alpha, phi=case.phi, ca=sum(parts.values()) if case.viscous else np.nan,
            **{"cn": 0.0, "cm": 0.0, **dict.fromkeys(self.unknown, np.nan), **last}, reynolds=FreeStream.of(case).reynolds(self.g.ref_diameter), ca_parts=parts,
            mesh=mesh, cp=cp, slices=[self._slice(case, values)], history={**history, "residual": 10.0 ** history["residual"]}, info={**info, **self._facts(case, folder, solved)},
        )

    def _skin_pressure(self, case: Su2Case, cp: np.ndarray):
        """Skin in body axes and the pressure coefficient of its faces."""
        raise NotImplementedError

    def _slice(self, case: Su2Case, values: dict[str, np.ndarray]) -> FieldSlice:
        """The flow in the plane of the body axis and the crossflow."""
        raise NotImplementedError

    def _drag(self, case: Su2Case, by_wall: dict[str, dict[str, float]]) -> dict[str, float]:
        """Axial force coefficient by cause. Without viscosity only the pressure ahead of the base is known."""
        parts = {"pressure": sum(by_wall[w.marker]["pressure"] for w in self.walls if w.counted and w.marker != BASE)}
        if case.viscous:
            parts |= {"friction": sum(f["friction"] for f in by_wall.values()), "base": by_wall.get(BASE, {"pressure": 0.0})["pressure"]}
            left_out = missing_drag(self.g, case)
            if left_out:
                parts["parts not in the mesh, estimated"] = left_out
        return parts

    def _facts(self, case: Su2Case, folder: Path, solved: dict[str, np.ndarray]) -> dict[str, Any]:
        """Size of the grid, resolution of the boundary layer and version of the solver."""
        logs = sorted(folder.glob("log-*.txt"))
        out: dict[str, Any] = {
            "cells": self.mesh.cell_count, "points": len(self.mesh.points), "su2": read_version(logs[-1]) if logs else "",
            "turbulence": case.turbulence, "altitude": case.altitude,
        }
        if case.viscous:
            wet = [self.mesh.markers[m][0].ravel() for m in self.mesh.titles if m not in (BASE, STING)]
            y_plus = solved["Y_Plus"][np.unique(np.concatenate(wet))]
            out |= {"y_plus_mean": round(float(y_plus.mean()), 3), "y_plus_max": round(float(y_plus.max()), 3)}
        return out


class AxisymmetricProblem(Problem):
    """The body without fins, in its meridian plane."""

    columns = {"ca": "CFx"}
    unknown = ("cl",)           # canted fins spin the vehicle in straight flight as well

    def _skin_pressure(self, case: Su2Case, cp: np.ndarray):
        return revolved_skin(self.mesh.points, self.skin, cp, self.g.length)

    def _slice(self, case: Su2Case, values: dict[str, np.ndarray]) -> FieldSlice:
        d, aft = self.g.ref_diameter, self.g.length
        return plane_slice(self.mesh.points, _triangles(self.mesh.cells), values, (-d, aft + 5.0 * d, -1.5 * d, 1.5 * d), d / 24.0, aft, case.phi, mirrored=True)


class SpaceProblem(Problem):
    """The whole vehicle, or one half of it if the flow is symmetric."""

    columns = {"ca": "CFx", "cn": "CFz", "cm": "CMy"}

    @property
    def half(self) -> bool:
        return SYMMETRY in self.mesh.markers

    def _skin_pressure(self, case: Su2Case, cp: np.ndarray):
        return body_skin(self.mesh.points, self.skin, cp, self.g.length, case.phi, self.half)

    def _slice(self, case: Su2Case, values: dict[str, np.ndarray]) -> FieldSlice:
        g, p = self.g, self.mesh.points
        if self.half:
            points, triangles = p[:, [0, 2]], _triangles(self.mesh.markers[SYMMETRY])
        else:
            table = np.column_stack(list(values.values()))
            points, triangles, table = cut_at_plane(p, _tetrahedra(self.mesh.cells), table)
            values = {"velocity": table[:, :3], "cp": table[:, 3], "mach": table[:, 4]}
        d = g.ref_diameter
        reach = max([0.5 * d] + [f.body_radius + f.span for f in g.fins]) + d
        return plane_slice(points, triangles, values, (-d, g.length + 5.0 * d, -reach, reach), d / 24.0, g.length, case.phi)


class WholeProblem(SpaceProblem):
    """Without a plane of symmetry there are a side force with its moment and a rolling moment too."""

    columns = {**SpaceProblem.columns, "cy": "CFy", "cs": "-CMz", "cl": "-CMx"}


# --- setting up -----------------------------------------------------------------------------------


def prepare(g: VehicleGeometry, cases: Sequence[Su2Case], workdir: Path, options: Su2Options = Su2Options()) -> Problem:
    """Mesh the vehicle for these cases, or read back a mesh made earlier.

    The cases have to agree on ``solver``, on whether there is viscosity and, in three dimensions, on
    ``phi``. The first cell on the wall suits the one with the thinnest boundary layer.
    """
    case = cases[0]
    flat = case.solver == "axisymmetric"
    if len({(c.solver, c.viscous, 0.0 if flat else c.phi) for c in cases}) != 1:
        raise ValueError("cases on one mesh have to use the same solver and roll angle, all with or all without viscosity")
    layers = wall_layers(cases, options, g)
    description = [_MESH_VERSION, geometry_key(g), _skin_key(g), case.solver, case.viscous, 0.0 if flat else case.phi, asdict(layers), options.refine, options.far]
    key = hashlib.sha256(json.dumps(description).encode()).hexdigest()[:12]
    stored = workdir / f"mesh-{key}.npz"
    if stored.exists():
        mesh = Mesh.load(stored)
    else:
        mesh = _meridian(g, case, layers, options) if flat else _space(g, case, layers, options)
    half = SYMMETRY in mesh.markers
    kind = AxisymmetricProblem if flat else SpaceProblem if half else WholeProblem
    reference = Reference(0.5 * g.ref_area if half else g.ref_area, g.ref_diameter, g.length)
    problem = kind(g, options, workdir, key, mesh, solver_walls(mesh, g, case.viscous), reference)
    if not stored.exists():
        workdir.mkdir(parents=True, exist_ok=True)
        mesh.merged({w.marker: w.patches for w in problem.walls}).write(problem.mesh_file)
        mesh.save(stored)       # last, so that its presence means that both are complete
    return problem


def _meridian(g: VehicleGeometry, case: Su2Case, layers: Layers, options: Su2Options) -> Mesh:
    pieces = wall_pieces(g) if case.viscous else with_sting(wall_pieces(g), g.ref_diameter)
    return meridian_mesh(rounded_tips(pieces, g.ref_diameter), g.ref_diameter, layers, refine=options.refine, far=options.far)


def _space(g: VehicleGeometry, case: Su2Case, layers: Layers, options: Su2Options) -> Mesh:
    """Mesh in three dimensions; of half the vehicle if the flow is symmetric.

    A skin from a CAD file may resist. Then the body and the fins that were recognised in the file are used instead.
    """
    try:
        half = symmetric(g, case.phi)
        skin = skin_surface(g, case.phi, half, refine=options.refine, inviscid=not case.viscous)
        mesh = space_mesh(skin, g.length, half, layers if case.viscous else None, refine=options.refine, far=options.far)
        if g.mesh is not None and g.fins and not case.viscous:
            mesh.notes.append("the fins of the CAD model keep their blunt trailing edges, and flow without viscosity loses lift there")
        return mesh
    except MeshingError as e:
        if g.mesh is None:
            raise
        mesh = _space(replace(g, mesh=None), case, layers, options)
        mesh.notes.append(f"the exact skin of the CAD model could not be meshed, so the body and fins recognised in it were used: {e}")
        return mesh


def _skin_key(g: VehicleGeometry) -> str:
    """Fingerprint of a skin from a CAD file, which ``geometry_key`` does not cover."""
    return "" if g.mesh is None else hashlib.sha256(np.round(g.mesh.vertices[g.mesh.faces], 6).tobytes()).hexdigest()


def solver_walls(mesh: Mesh, g: VehicleGeometry, viscous: bool) -> list[Wall]:
    """The solid boundaries SU2 is given: every patch, or in inviscid flow the vehicle as a single one.

    Where two flat slip walls of different slope meet, SU2 takes the normal velocity of both away and so
    brings the flow to rest. On a cone followed by a cylinder that adds 5 percent of drag.
    """
    patches = [m for m in mesh.titles if m != STING]
    if not viscous:
        return [Wall(_BODY, tuple(patches))] + ([Wall(STING, (STING,), counted=False)] if STING in mesh.titles else [])
    roughness = {part.name: part.roughness for part in [*g.segments, *g.fins]}
    return [Wall(m, (m,), 0.0 if m == BASE else roughness.get(mesh.titles[m], 0.0)) for m in patches]


def wall_layers(cases: Sequence[Su2Case], options: Su2Options, g: VehicleGeometry) -> Layers:
    """Cells on the skin that resolve the boundary layer of every case.

    The first height puts ``y_plus`` at a tenth of the length, from the flat-plate friction law
    Cf = 0.0576 Re^-0.2 with an adiabatic wall at T_w = T (1 + 0.178 M^2); further aft it is lower. The
    total is 1.3 times the turbulent thickness 0.37 x Re^-0.2 at the tail. Heights grow by 1.2 from one
    cell to the next, and by 1.3 in three dimensions, where cells are dear. Without viscosity a few
    layers remain in the meridian plane, for accuracy.

    Wall functions would allow far fewer cells, but those of SU2 8.5 raise the pressure on the whole wall:
    by 0.07 of the dynamic pressure at Mach 0.3, which a blunt base does not balance.
    """
    if not cases[0].viscous:
        return Layers(0.01 * g.ref_diameter / options.refine, 1.2, 0.1 * g.ref_diameter)
    first, thickness = [], []
    for case in cases:
        air = FreeStream.of(case)
        hot = 1.0 + 0.178 * case.mach**2
        friction = 0.0576 * air.reynolds(0.1 * g.length) ** -0.2 * (1.0 + 0.15 * case.mach**2) ** -0.58
        first.append(options.y_plus * air.viscosity * hot**1.76 / air.density / (air.speed * np.sqrt(0.5 * friction * hot)))
        thickness.append(1.3 * 0.37 * g.length * air.reynolds(g.length) ** -0.2)
    return Layers(float(min(first)), 1.2 if cases[0].solver == "axisymmetric" else 1.3, float(max(thickness)))


def missing_drag(g: VehicleGeometry, case: Su2Case) -> float:
    """Axial force coefficient of the parts that are not in the mesh, from the engineering model.

    In axisymmetric flow those are the fins and all small parts, in three dimensions only the small
    ones: launch lugs, rail buttons and protuberances. It is the difference that leaving them out makes.
    """
    bare = replace(g, fins=[] if case.solver == "axisymmetric" else g.fins, drag_items=[])
    if len(bare.fins) == len(g.fins) and not g.drag_items:
        return 0.0
    from ..build import build_aero
    from ..coefficients import static_coefficients

    whole, meshed = (float(static_coefficients(build_aero(v), case.mach, case.alpha, phi=case.phi, altitude=case.altitude)["ca"]) for v in (g, bare))
    return whole - meshed


def _triangles(cells: list[np.ndarray]) -> np.ndarray:
    """Faces of a plane mesh, with quadrilaterals cut in two."""
    return np.concatenate([part for c in cells for part in ([c] if c.shape[1] == 3 else [c[:, [0, 1, 2]], c[:, [0, 2, 3]]])])


def _tetrahedra(cells: list[np.ndarray]) -> np.ndarray:
    """Cells of a mesh in space, with prisms cut in three."""
    prism = ([0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5])
    return np.concatenate([part for c in cells for part in ([c] if c.shape[1] == 4 else [c[:, k] for k in prism])])
