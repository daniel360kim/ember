"""Subsonic potential flow around a body with fins, as one linear system.

**Compressibility.** With the free stream close to the body axis z, the linearised potential
obeys ``phi_xx + phi_yy + beta^2 phi_zz = 0`` with ``beta^2 = 1 - M^2``. Shrinking the lateral
coordinates turns this into Laplace's equation (Goethert's rule)::

    (x', y', z') = (beta x, beta y, z)      U' = (beta Ux, beta Uy, Uz)      phi' = beta^2 phi

A wall that is impermeable in the primed flow lets no linearised mass flux through in the real
one, for any slope of the wall. Bernoulli's equation in the primed flow gives, for unit
free-stream speed,

    cp = (U'^2 - V'^2) / beta^2 = -2 U.grad(phi) - (phi_x^2 + phi_y^2 + beta^2 phi_z^2).

With this second-order pressure linearised flow conserves momentum: a closed body has no drag at
any Mach number. Its weak spot is a blunt stagnation point, where it gives 1 / beta^2 instead of
1 + M^2 / 4; forces keep it, displayed pressures are capped at the isentropic stagnation value.

**Unknowns.** On the body, the perturbation potential of each panel: sources of strength
``-U.n`` and doublets of strength ``phi`` together leave no perturbation inside (Morino & Kuo,
AIAA J. 12, 1974). On the fins, the circulation of each vortex ring, for tangential flow at the
control points. The solution is linear in the onset flow, so three right-hand sides cover every
angle of attack and roll angle.

**Loads.** Pressure on the skin, the base left out, and the Kutta-Joukowski force on every vortex
segment on the fins. That force includes the edge suction of attached flow, without which the
normal force of a three-finned rocket would wrongly depend on the roll angle.

Potential flow does not give drag, stall, or the viscous crossflow force that grows with the
square of the angle of attack. The engineering model has those.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ...core.constants import GAMMA_AIR
from ...geometry.model import TriMesh, VehicleGeometry
from ..solution import FlowSolution
from .gradient import SurfaceGradient
from .mesh import FinLattice, panel_layout
from .singularities import Quads, doublet_normal_velocity, doublet_potential, doublet_velocity, potentials, source_velocity

MAX_MACH = 0.9
MAX_ALPHA = np.radians(30.0)
_SEPARATION = np.radians(10.0)      # beyond this the attached-flow assumption is doubtful


def require_covered(mach: float, alpha: float = 0.0) -> None:
    """Raises ``ValueError`` for a flow that is beyond linear theory. ``alpha`` in rad."""
    if not 0.0 <= mach <= MAX_MACH:
        raise ValueError(f"the panel method covers Mach 0 to {MAX_MACH}, not {mach}; use a CFD solver or the engineering model there")
    if not 0.0 <= alpha <= MAX_ALPHA:
        raise ValueError(f"the panel method covers angles of attack from 0 to {np.degrees(MAX_ALPHA):.0f} deg, not {np.degrees(alpha):.1f}")


class PanelSystem:
    """The flow around one shape at one Mach number, for any angle of attack.

    Building it assembles and factorises the matrix, about a second for 2500 panels;
    :meth:`solve` then takes about a millisecond.
    """

    def __init__(self, g: VehicleGeometry, mach: float = 0.0, resolution: int = 2500):
        """``resolution`` is the approximate number of panels; memory is 8 bytes times its square."""
        require_covered(mach)
        start = time.perf_counter()
        self.geometry, self.mach, self.beta = g, float(mach), float(np.sqrt(1.0 - mach**2))
        self._stretch = np.array([self.beta, self.beta, 1.0])
        self.grid, self.fins = panel_layout(g, resolution)
        self._body = self.grid.quads(self._stretch) if self.grid else Quads(np.empty((0, 3)), np.empty((0, 4), int))
        self._rings = _FinRings(self.fins, self._stretch) if self.fins else None
        self._skin = self.grid.skin_rows * self.grid.shape[1] if self.grid else 0       # the first panels of the body

        self._potential, self._circulation = self._solve_unit_onsets()
        self._skin_velocity = self._surface_velocity()[: self._skin]
        if self._rings:
            points, self._segments, sets = self._rings.segments()
            self._segment_points = points / self._stretch
            self._segment_circulation = self._rings.net_circulation(self._circulation)
            self._segment_velocity = np.eye(3) + self._perturbation(points, sets)
        self._mesh, self._panel_of_face = self._display_mesh()
        self.seconds = time.perf_counter() - start

    # -- linear system ---------------------------------------------------------------

    def _solve_unit_onsets(self) -> tuple[np.ndarray, np.ndarray]:
        """Body potential (N, 3) and fin circulation (M, 3) for unit onset flow along x', y', z'."""
        body, rings = self._body, self._rings
        n, m = len(body), rings.count if rings else 0
        a, rhs = np.empty((n + m, n + m), order="F"), np.empty((n + m, 3))
        rhs[:n] = -potentials(body.centroid, body, body.normal, a[:n, :n])
        a[np.arange(n), np.arange(n)] = -0.5                    # seen from just inside the panel
        if rings:
            p, tangency = rings.control, rings.tangency
            a[:n, n:] = rings.potential(body.centroid)
            a[n:, :n] = doublet_normal_velocity(p, tangency, body)
            a[n:, n:] = rings.normal_velocity(p, rings.normal, rings.fin_set)
            rhs[n:] = -tangency - np.einsum("tc,tck->tk", tangency, source_velocity(p, body, body.normal))
        x = lu_solve(lu_factor(a, overwrite_a=True, check_finite=False), rhs, check_finite=False)
        if not np.isfinite(x).all():
            raise ArithmeticError("the panel system is singular; check the geometry for body segments or fins of zero size")
        return x[:n], x[n:]

    def _surface_velocity(self) -> np.ndarray:
        """Total velocity (N, 3, 3) on the body panels per unit onset."""
        if not self.grid:
            return np.empty((0, 3, 3))
        z = self._body.centroid[:, 2].reshape(self.grid.shape)
        seams = np.zeros(self.grid.shape, bool)
        for f in self.fins:                                     # the potential jumps across a fin and its wake
            seams[:, f.line] |= z[:, f.line] < f.rings[0, 0, 2]
        n = self._body.normal
        return np.eye(3) - n[:, :, None] * n[:, None, :] + SurfaceGradient(self._body, seams)(self._potential)

    def _perturbation(self, points: np.ndarray, fin_set: np.ndarray) -> np.ndarray:
        """Perturbation velocity (T, 3, 3) per unit onset at stretched points.

        ``fin_set`` is the set of fins each point belongs to, -1 in the open flow.
        """
        v = source_velocity(points, self._body, self._body.normal) + doublet_velocity(points, self._body, self._potential)
        return v + self._rings.velocity(points, self._circulation, fin_set) if self._rings else v

    # -- results ---------------------------------------------------------------------

    def solve(self, alpha: float, phi: float = 0.0) -> FlowSolution:
        """Loads and surface pressure at angle of attack ``alpha`` and roll angle ``phi`` (rad).

        ``ca`` is NaN, because potential flow has no meaningful drag. The axial force of the
        pressure on forebody and fins is in ``ca_parts`` for information. ``info`` splits the
        normal force into body and fins.
        """
        require_covered(self.mach, alpha)
        u = _onset(alpha, phi) * self._stretch
        skin_cp, points, force = self._skin_loads(u)
        body = self._coefficients(points, force, phi)
        fin_cp, points, force = self._fin_loads(u)
        fins = self._coefficients(points, force, phi)
        total = {k: body[k] + fins[k] for k in body}

        sonic, stagnation = self._isentropic_cp(1.0), self._isentropic_cp(0.0)
        area = self._body.area[: self._skin]
        supersonic = float(area[skin_cp < sonic].sum() / area.sum()) if self.grid else 0.0
        rings = self._rings.count if self._rings else 0
        info = {
            "panels": len(self._body) + rings, "skin_panels": self._skin, "fin_panels": rings,
            "seconds": self.seconds, "converged": True, "warnings": self._warnings(alpha, supersonic),
            "cn_body": body["cn"], "cn_fins": fins["cn"], "supersonic_share": supersonic,
        }
        return FlowSolution(
            source="panel", mach=self.mach, alpha=float(alpha), phi=float(phi), ca=float("nan"), cn=total["cn"], cm=total["cm"],
            cy=total["cy"], cl=total["cl"], cs=total["cs"], ca_parts={"pressure": total["ca"]}, mesh=self._mesh,
            cp=np.minimum(np.concatenate([skin_cp, fin_cp]), stagnation)[self._panel_of_face], info=info,
        )

    def velocity(self, points: np.ndarray, alpha: float, phi: float = 0.0) -> np.ndarray:
        """Velocity (T, 3) of the air over the free-stream speed at body-frame points (T, 3) off the surface.

        It is reliable from about half a panel away from the skin.
        """
        onset = _onset(alpha, phi)
        slope = self._perturbation(points * self._stretch, np.full(len(points), -1)) @ (onset * self._stretch)
        return onset + slope * self._stretch / self.beta**2

    def pressure(self, velocity: np.ndarray, alpha: float, phi: float = 0.0) -> np.ndarray:
        """Pressure coefficient (...) that goes with a ``velocity`` (..., 3) from :meth:`velocity`."""
        onset = _onset(alpha, phi)
        slope = velocity - onset
        return -2.0 * slope @ onset - ((slope * self.beta / self._stretch) ** 2).sum(-1)

    def _skin_loads(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pressure coefficient, points and force over dynamic pressure of the skin panels."""
        q, n = self._body, self._skin
        cp = (u @ u - ((self._skin_velocity @ u) ** 2).sum(1)) / self.beta**2
        area = q.area[:n, None] * q.normal[:n] * self._stretch / self.beta**2       # back to real area vectors
        return cp, q.centroid[:n] / self._stretch, -cp[:, None] * area

    def _fin_loads(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The same for the fins, but with the pressure on both faces of each lattice panel and
        the force on each vortex segment."""
        if not self._rings:
            return np.empty(0), np.empty((0, 3)), np.empty((0, 3))
        velocity = self._segment_velocity @ u
        force = 2.0 * (self._segment_circulation @ u)[:, None] * np.cross(velocity, self._segments)
        force = force * self._stretch / self.beta**4            # pressure scales by 1/beta^2, area as on the skin
        return self._rings.face_pressures(force, velocity, u, self.beta), self._segment_points, force

    def _coefficients(self, points: np.ndarray, force: np.ndarray, phi: float) -> dict[str, float]:
        """Resultant in the convention of ``aero/database.py``."""
        area, d = self.geometry.ref_area, self.geometry.ref_diameter
        c, s = np.cos(phi), np.sin(phi)
        f, m = force.sum(0) / area, np.cross(points, force).sum(0) / (area * d)
        return {
            "ca": float(-f[2]), "cn": float(-c * f[0] - s * f[1]), "cy": float(s * f[0] - c * f[1]),
            "cm": float(s * m[0] - c * m[1]), "cs": float(c * m[0] + s * m[1]), "cl": float(m[2]),
        }

    def _isentropic_cp(self, local_mach: float) -> float:
        """Pressure coefficient where the flow reaches ``local_mach`` without losses."""
        if self.mach == 0.0:
            return 1.0 if local_mach == 0.0 else -np.inf
        k = GAMMA_AIR
        ratio = (2.0 + (k - 1.0) * self.mach**2) / (2.0 + (k - 1.0) * local_mach**2)
        return 2.0 / (k * self.mach**2) * (ratio ** (k / (k - 1.0)) - 1.0)

    def _warnings(self, alpha: float, supersonic: float) -> list[str]:
        out = list(self.grid.warnings) if self.grid else []
        if supersonic > 0.02:
            out.append(f"the flow is locally supersonic on {100 * supersonic:.0f}% of the skin, beyond linear theory; use the CFD solver")
        if alpha > _SEPARATION:
            out.append(f"fins and body are probably stalling at {np.degrees(alpha):.0f} deg; the panel method assumes attached flow")
        return out

    def _display_mesh(self) -> tuple[TriMesh, np.ndarray]:
        """The skin without its base and both faces of every fin; also the panel behind each triangle."""
        vertices, quads = [], []
        if self.grid:
            vertices.append(self.grid.points[: self.grid.skin_rows + 1].reshape(-1, 3))
            quads.append(self.grid.corners(self.grid.skin_rows))
        for side in (1, -1):
            for f in self.fins:
                face = f.planform + side * 0.5 * self.geometry.fins[f.fin_set].thickness * f.tangency
                quads.append(_lattice_corners(1, *face.shape[:2])[:, ::side] + sum(map(len, vertices)))
                vertices.append(face.reshape(-1, 3))
        points, quad = np.concatenate(vertices), np.concatenate(quads)
        faces = quad[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        panel = np.repeat(np.arange(len(quad)), 2)
        a, b, c = points[faces].transpose(1, 0, 2)
        size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        real = size > 1e-12 * self.geometry.ref_area            # panels at the nose tip are single triangles
        faces, panel = faces[real], panel[real]
        split = int(np.searchsorted(panel, self._skin))
        return TriMesh(points, faces, {"body": (0, split), "fins": (split, len(faces))}), panel


class _FinRings:
    """The lattices of all fins, in stretched coordinates.

    Every ring at the trailing edge continues into a strip of the wake with the same circulation
    (the Kutta condition), so the wake adds panels but no unknowns.
    """

    def __init__(self, fins: list[FinLattice], stretch: np.ndarray):
        self.corners = np.stack([f.rings for f in fins]) * stretch      # (F, nc + 1, ns + 1, 3)
        self.shape = (len(fins), self.corners.shape[1] - 1, self.corners.shape[2] - 1)
        self.count = int(np.prod(self.shape))
        per_fin = self.shape[1] * self.shape[2]
        self.control = (np.stack([f.control for f in fins]) * stretch).reshape(-1, 3)
        self.fin_set = np.repeat([f.fin_set for f in fins], per_fin)
        self.normal = np.repeat([f.normal for f in fins], per_fin, axis=0)
        tangency = np.stack([f.tangency for f in fins]) / stretch       # normals of a stretched surface
        self.tangency = np.repeat(tangency / np.linalg.norm(tangency, axis=1, keepdims=True), per_fin, axis=0)
        p = np.stack([f.planform for f in fins])
        diagonals = p[:, 1:, 1:] - p[:, :-1, :-1], p[:, 1:, :-1] - p[:, :-1, 1:]
        self.area = 0.5 * np.linalg.norm(np.cross(*diagonals), axis=-1).ravel()     # of the real panels, not stretched

        self._rings = Quads(self.corners.reshape(-1, 3), _lattice_corners(*self.corners.shape[:3]))
        self._wakes = [self._wake(k, f, stretch) for k, f in enumerate(fins)]

    def _wake(self, index: int, f: FinLattice, stretch: np.ndarray) -> tuple[Quads, slice, int, np.ndarray]:
        """Wake panels, the rings they continue, the fin set, and a vortex core per panel edge."""
        _, nc, ns = self.shape
        sheet = f.wake * stretch
        quads = Quads(sheet.reshape(-1, 3), _lattice_corners(1, *sheet.shape[:2]))
        core = np.full((len(quads), 4), np.linalg.norm(sheet[0, -1] - sheet[0, 0]) / ns)      # one strip wide
        core[::ns, 0] = 0.0                                     # the root vortex must cancel the one on the skin exactly
        last = (index * nc + nc - 1) * ns
        return quads, slice(last, last + ns), f.fin_set, core

    @staticmethod
    def _core(fin_set: np.ndarray, source: int, core: np.ndarray) -> np.ndarray:
        """Vortex cores of a wake for points of the given fin sets.

        Points on other fins or in the open flow may lie anywhere between the trailing vortices
        and must see a smooth sheet. The set that sheds the wake sees it from upstream only and
        gets the exact vortices.
        """
        return (fin_set != source)[:, None, None] * core

    def _per_strip(self, influence: np.ndarray) -> np.ndarray:
        """Influence (T, ns) of whole wake strips from that of their panels."""
        points, panels = influence.shape
        return influence.reshape(points, panels // self.shape[2], self.shape[2]).sum(1)

    def potential(self, points: np.ndarray) -> np.ndarray:
        """Potential (T, M) of unit circulations."""
        out = doublet_potential(points, self._rings)
        for quads, rings, _, _ in self._wakes:
            out[:, rings] += self._per_strip(doublet_potential(points, quads))
        return out

    def normal_velocity(self, points: np.ndarray, normals: np.ndarray, fin_set: np.ndarray) -> np.ndarray:
        """Velocity (T, M) along ``normals`` of unit circulations, at points of the given fin sets."""
        out = doublet_normal_velocity(points, normals, self._rings)
        for quads, rings, source, core in self._wakes:
            out[:, rings] += self._per_strip(doublet_normal_velocity(points, normals, quads, self._core(fin_set, source, core)))
        return out

    def velocity(self, points: np.ndarray, circulation: np.ndarray, fin_set: np.ndarray) -> np.ndarray:
        """Velocity (T, 3, K) of ring circulations (M, K), at points of the given fin sets."""
        out = doublet_velocity(points, self._rings, circulation)
        for quads, rings, source, core in self._wakes:
            strength = np.tile(circulation[rings], (len(quads) // self.shape[2], 1))
            out += doublet_velocity(points, quads, strength, self._core(fin_set, source, core))
        return out

    def segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Midpoints, vectors and fin sets (2 M,) of the vortex segments that carry load.

        First the bound segment of each ring, tip to root, then the chordwise segment on its
        outboard side, rear to front: the directions of positive circulation. The chordwise
        segments at the root carry none, because the circulation continues in the body.
        """
        p = self.corners
        start = np.stack([p[:, :-1, 1:], p[:, 1:, 1:]]).reshape(-1, 3)
        end = np.stack([p[:, :-1, :-1], p[:, :-1, 1:]]).reshape(-1, 3)
        return 0.5 * (start + end), end - start, np.tile(self.fin_set, 2)

    def net_circulation(self, circulation: np.ndarray) -> np.ndarray:
        """Circulation (2 M, K) of those segments, the difference of the rings they separate."""
        ring = circulation.reshape(*self.shape, -1)
        bound = np.diff(ring, axis=1, prepend=0.0)
        chordwise = -np.diff(ring, axis=2, append=0.0)
        return np.stack([bound, chordwise]).reshape(2 * self.count, -1)

    def face_pressures(self, force: np.ndarray, velocity: np.ndarray, u: np.ndarray, beta: float) -> np.ndarray:
        """Pressure coefficients (2 M,), first on the faces toward ``normal``, then on the others."""
        bound, chordwise = (force * np.tile(self.normal, (2, 1))).sum(1).reshape(2, *self.shape)
        inboard = np.concatenate([np.zeros_like(chordwise[:, :, :1]), chordwise[:, :, :-1]], axis=2)
        jump = (bound + 0.5 * (chordwise + inboard)).ravel() / self.area
        v = velocity[: self.count]
        in_plane = v - (v * self.normal).sum(1, keepdims=True) * self.normal
        mean = (u @ u - (in_plane**2).sum(1)) / beta**2
        return np.concatenate([mean - 0.5 * jump, mean + 0.5 * jump])


def _onset(alpha: float, phi: float) -> np.ndarray:
    """Velocity of the air relative to the vehicle, over its magnitude."""
    return -np.array([np.sin(alpha) * np.cos(phi), np.sin(alpha) * np.sin(phi), np.cos(alpha)])


def _lattice_corners(count: int, m: int, n: int) -> np.ndarray:
    """Vertex numbers (count (m-1) (n-1), 4) of the panels of ``count`` arrays of m by n points.

    With m running aft and n outboard, the panels face increasing azimuth.
    """
    i = np.arange(count * m * n).reshape(count, m, n)
    return np.stack([i[:, 1:, :-1], i[:, :-1, :-1], i[:, :-1, 1:], i[:, 1:, 1:]], axis=-1).reshape(-1, 4)
