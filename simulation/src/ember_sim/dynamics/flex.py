r"""First lateral bending mode of the airframe, in both planes.

A long rocket bends like a free-free beam. What matters for control is that the gyro sits on
the bent airframe: moving the gimbal rings the mode, and the loop sees that ring as body
rate. With the lateral displacement split into rigid motion and ``phi(z) q(t)``, and ``phi``
orthogonal to translation and rotation, the deflection obeys::

    M (q'' + 2 zeta w q' + w^2 q) = Q        for each lateral plane

with the modal mass ``M`` and the generalized force ``Q``, the sum of

  * ``phi(z_p) F``: the lateral component ``F`` of the thrust, at the gimbal pivot ``z_p``;
  * ``(m l phi(z_p) - (J + m l^2) phi'(z_p)) d''``: the inertial reaction to swinging the motor
    by the gimbal angle ``d``, from the kinetic energy of a rigid body of mass ``m`` and
    transverse inertia ``J`` that hangs from the pivot with its centre ``l`` behind it. It grows
    with the square of the frequency, overtakes the thrust at the tail-wags-dog frequency
    (around 5 to 10 Hz for model rockets) and dominates at bending frequencies;
  * ``-rho |v| sum_i A_i phi(z_i) v_i / 2``: lift of the nose and fins, each from its own lateral
    velocity through the air ``v_i = v + (w x r_i) + phi(z_i) q'``, with ``A_i`` the normal-force
    slope in m^2 per radian. This is linear in the angle of attack and quasi-steady. The ``q'``
    term is the aerodynamic damping of the mode.

The rigid-body motion does not feel the bending. What is left out there is the tilt of the
thrust line and of the fins by the bent airframe, a fraction ``T |phi'| / (M w^2)`` of the
gimbal angle: below 1 percent for a 1 kg, 1 m rocket with 15 N of thrust and a mode above
30 Hz.

Use it where the mode is within reach of the control loop. An explicit integrator needs
around ten steps per period, and short tube airframes bend at well over 100 Hz, where the
only effect of this module is to slow the simulation down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.linalg import eigh
from torch import Tensor

from ..core.constants import P_SL
from ..core.interp import Table1D
from ..core.math3d import safe_norm
from ..core.params import EpisodeParams
from ..core.state import S
from ..geometry.build import BuiltGeometry, component_names
from ..geometry.model import MassItem, combine_mass
from ..spec.materials import resolve_material
from ..spec.vehicle import Stage, Structure
from .actuators import GimbalServo
from .interfaces import EpisodeContext, Kinematics, ModuleOutput, PlantModule, PropulsionModel


@dataclass(frozen=True)
class BendingMode:
    """First free-free mode, scaled to a displacement of 1 at the aft end."""

    frequency: float            # Hz
    modal_mass: float           # kg, integral of (mass per length) * shape^2
    z: np.ndarray               # (N,) m, ascending stations
    shape: np.ndarray           # (N,) lateral displacement
    slope: np.ndarray           # (N,) 1/m, its derivative along z

    def at(self, station: float) -> tuple[float, float]:
        """Displacement and slope at a station; straight beyond the ends."""
        weights, i = _hermite(self.z, station)
        nodal = np.ravel(np.column_stack([self.shape, self.slope]))[2 * i:2 * i + 4]
        return float(weights[0] @ nodal), float(weights[1] @ nodal)


def first_bending_mode(
    edges: Sequence[float],
    stiffness: Sequence[float],
    mass_per_length: Sequence[float],
    point_masses: Sequence[tuple[float, float]] = (),
    *,
    elements: int = 48,
) -> BendingMode:
    """Frequency and shape of the first bending mode of a free-free Euler-Bernoulli beam.

    Args:
        edges: (S + 1,) ascending stations bounding S uniform sections, m.
        stiffness: (S,) bending stiffness E I, N m^2; ``pi / 64 (D^4 - d^4) E`` for a tube.
        mass_per_length: (S,) structural and distributed mass, kg/m.
        point_masses: (station, mass) of everything concentrated, m and kg.
        elements: finite elements, shared among the sections by length.

    Joints, couplers and shear make real airframes softer than this. With a measured
    frequency, use ``dataclasses.replace(mode, frequency=measured)`` and keep the shape.
    """
    edges, ei, mu = np.asarray(edges, float), np.asarray(stiffness, float), np.asarray(mass_per_length, float)
    if len(edges) != len(ei) + 1 or len(ei) != len(mu) or np.any(np.diff(edges) <= 0):
        raise ValueError("a beam needs ascending section edges, and one stiffness and one mass per length for each section between them")
    if np.any(ei <= 0) or np.any(mu <= 0):
        raise ValueError("every beam section needs positive stiffness and mass; spread the mass of heavy parts over their length or pass them as point masses")
    pieces = [max(1, math.ceil(elements * length / (edges[-1] - edges[0]))) for length in np.diff(edges)]
    z = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b, n in zip(edges, edges[1:], pieces)] + [edges[-1:]])
    k, m = np.zeros((2, 2 * len(z), 2 * len(z)))
    for i, (h, s) in enumerate(zip(np.diff(z), np.repeat(np.arange(len(ei)), pieces))):
        block = np.s_[2 * i:2 * i + 4, 2 * i:2 * i + 4]
        # Hermite beam element with consistent mass, unknowns (displacement, slope) at each end.
        unit = np.diag([1.0, h, 1.0, h])
        k[block] += ei[s] / h**3 * unit @ [[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]] @ unit
        m[block] += mu[s] * h / 420 * unit @ [[156, 22, 54, -13], [22, 4, 13, -3], [54, 13, 156, -22], [-13, -3, -22, 4]] @ unit
    for station, mass in point_masses:
        weights, i = _hermite(z, station)
        m[2 * i:2 * i + 4, 2 * i:2 * i + 4] += mass * np.outer(weights[0], weights[0])
    # The two lowest modes are rigid translation and rotation at zero frequency.
    (w2,), v = eigh(k, m, subset_by_index=[2, 2])
    v = v[:, 0] / v[0, 0]
    return BendingMode(math.sqrt(w2) / (2 * math.pi), float(v @ m @ v), z, v[::2], v[1::2])


def _hermite(z: np.ndarray, station: float) -> tuple[np.ndarray, int]:
    """Weights (2, 4) giving displacement and slope at ``station`` from the unknowns of element ``i``."""
    if station < z[0]:
        return np.array([[1.0, station - z[0], 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), 0
    if station > z[-1]:
        return np.array([[0.0, 0.0, 1.0, station - z[-1]], [0.0, 0.0, 0.0, 1.0]]), len(z) - 2
    i = min(int(np.searchsorted(z, station, side="right")) - 1, len(z) - 2)
    h = z[i + 1] - z[i]
    s = (station - z[i]) / h
    value = [1 - 3 * s**2 + 2 * s**3, h * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, h * (s**3 - s**2)]
    slope = [6 * (s**2 - s) / h, 1 - 4 * s + 3 * s**2, 6 * (s - s**2) / h, 3 * s**2 - 2 * s]
    return np.array([value, slope]), i


class FlexModule(PlantModule):
    """Bending of the airframe as seen by the IMU and the gimbal.

    The state ``flex`` is ``(qx, qy, qx', qy')``: deflection of the aft end toward body +x and
    +y, m, and its rate. Results are left in ``PlantOutput.aux`` as rotation vectors of the
    local airframe relative to the body frame, to be added to the rigid-body quantities:
    ``flex_angle_imu`` (rad), ``flex_rate_imu`` (rad/s), ``flex_angle_gimbal`` (rad), and the
    lateral acceleration ``flex_accel_imu`` (m/s^2) an accelerometer there picks up.

    Args:
        modes: mode for one or more values of the propellant mass left in all motors, kg. The
            frequency rises as the motor empties, so give at least the full and empty motor.
        damping_ratio: structural damping.
        gimbal_station, imu_station: m, body frame.
        lift: (station, slope) of the lifting parts, m and m^2 per radian.
        servo: the plant's gimbal servo, or None without thrust vectoring.
        swinging: what moves with the gimbal, for the same propellant masses as ``modes``.
    """

    states = {"flex": 4}

    def __init__(self, modes: Mapping[float, BendingMode], *, damping_ratio: float, gimbal_station: float, imu_station: float,
                 lift: Sequence[tuple[float, float]] = (), servo: GimbalServo | None = None, swinging: Mapping[float, MassItem] | None = None):
        super().__init__()
        self.damping_ratio, self.servo = damping_ratio, servo
        stations, slopes = np.array(lift, float).reshape(-1, 2).T
        masses, rows = sorted(modes), []
        for propellant in masses:
            mode = modes[propellant]
            pivot, pivot_slope = mode.at(gimbal_station)
            body = swinging[propellant] if swinging else MassItem("none", 0.0, np.zeros(3), np.zeros((3, 3)))
            lever = gimbal_station - body.cg[2]
            reaction = body.mass * lever * pivot - (body.inertia[0, 0] + body.mass * lever**2) * pivot_slope
            phi = np.array([mode.at(z)[0] for z in stations])
            # Sums over the lifting stations, so that their number does not matter at run time.
            lifts = phi @ slopes, phi @ (slopes * stations), phi**2 @ slopes
            rows.append([2 * math.pi * mode.frequency, 1 / mode.modal_mass, pivot, pivot_slope, reaction, *mode.at(imu_station), *lifts])
        if len(masses) == 1:
            masses, rows = [masses[0], masses[0] + 1.0], rows * 2
        self.modal = Table1D(masses, np.array(rows))

    def contribute(self, k: Kinematics, ctx: EpisodeContext) -> ModuleOutput:
        p = self.modal(k.propulsion.prop_mass.sum(-1))
        w, inverse_mass, at_gimbal, gimbal_slope, reaction, at_imu, imu_slope, lift, lift_z, lift_phi = p.split(1, dim=-1)
        q, q_rate = self._state(k, "flex").split(2, dim=-1)

        turning = torch.stack([k.omega_b[:, 1], -k.omega_b[:, 0]], dim=-1)      # lateral velocity per metre above the CG
        flow = lift * k.v_air_b[:, :2] + (lift_z - k.mass.cg[:, 2:3] * lift) * turning + lift_phi * q_rate
        force = at_gimbal * k.thrust.force_b[:, :2] - 0.5 * k.air.density * safe_norm(k.v_air_b) * flow
        if self.servo is not None:
            angle = k.x[:, S.GIMBAL]
            _, swing_accel = self.servo.motion(angle, *self.servo.rates(angle, k.x[:, S.GIMBAL_RATE], k.u[:, :2], ctx.ep), ctx.ep)
            force = force + reaction * swing_accel
        q_accel = inverse_mass * force - 2.0 * self.damping_ratio * w * q_rate - w**2 * q
        return ModuleOutput(
            xdot={"flex": torch.cat([q_rate, q_accel], dim=-1)},
            aux={
                "flex_angle_imu": _rotation(imu_slope * q),
                "flex_rate_imu": _rotation(imu_slope * q_rate),
                "flex_accel_imu": torch.cat([at_imu * q_accel, torch.zeros_like(w)], dim=-1),
                "flex_angle_gimbal": _rotation(gimbal_slope * q),
            },
        )


def _rotation(slope: Tensor) -> Tensor:
    """Rotation vector of an airframe whose axis leans by ``slope`` = (dx/dz, dy/dz)."""
    x, y = slope.split(1, dim=-1)
    return torch.cat([-y, x, torch.zeros_like(x)], dim=-1)


# --- from a vehicle ---------------------------------------------------------------------------------


def build_flex(
    structure: Structure,
    stages: Sequence[Stage],
    built: BuiltGeometry,
    motors: PropulsionModel,
    *,
    gimbal_station: float,
    imu_station: float,
    lift: Sequence[tuple[float, float]] = (),
    servo: GimbalServo | None = None,
    mount: MassItem | None = None,
) -> FlexModule:
    """Bending mode of one flight configuration, computed from its tubes, parts and motors.

    The body components carry the stiffness, with the modulus of their material and their wall
    thickness; internal tubes and couplers are left out, and joints count as rigid. These
    errors have opposite signs. All motors are taken to burn together from full to empty.

    ``structure.frequency_hz``, if given, is the measured frequency with loaded motors. It
    rescales the computed frequencies and is required for a stage that comes from a CAD file,
    which is then taken as uniformly stiff.

    Args:
        built: result of ``geometry.build_geometry(stages)``.
        lift: see :class:`FlexModule`; the small-angle slopes of the nose and of each fin set.
        mount: moving part of the gimbal, which ``built`` already counts as airframe.
    """
    sections = _skin(stages, built, measured=structure.frequency_hz is not None)
    edges = [sections[0][0], *(fore for _, fore, _, _ in sections)]
    parts = [i for i in built.items if i.kind not in ("nose_cone", "body_tube", "transition")]
    # A weighed airframe is heavier or lighter than its drawing; spread the difference evenly.
    scale = built.airframe.mass / (sum((fore - aft) * mu for aft, fore, _, mu in sections) + sum(i.mass for i in parts))
    stiffness, mu = [ei for _, _, ei, _ in sections], [scale * m for *_, m in sections]
    fixed = [(z, scale * mass) for i in parts for z, mass in _dumbbell(i)]

    modes, swinging = {}, {}
    for left, installed in _motors_through_burn(motors):
        points = fixed + [point for body, _ in installed for point in _dumbbell(body)]
        modes[left] = first_bending_mode(edges, stiffness, mu, points)
        moving = [body for body, gimbaled in installed if gimbaled]
        swinging[left] = combine_mass([*moving, mount] if mount else moving)
    if structure.frequency_hz is not None:
        ratio = structure.frequency_hz / modes[max(modes)].frequency
        modes = {left: replace(mode, frequency=ratio * mode.frequency) for left, mode in modes.items()}
    return FlexModule(modes, damping_ratio=structure.damping_ratio, gimbal_station=gimbal_station, imu_station=imu_station, lift=lift, servo=servo, swinging=swinging)


def _motors_through_burn(motors: PropulsionModel, instants: int = 5) -> list[tuple[float, list[tuple[MassItem, bool]]]]:
    """Propellant left, and the cases and grains with whether they swing, at instants of the burn."""
    t = torch.linspace(0.0, max(motors.burn_time.tolist(), default=0.0), instants, dtype=torch.float64).unsqueeze(-1)
    state = motors.sample(t, t.new_zeros(instants, motors.count), torch.full_like(t, P_SL), EpisodeParams.nominal(instants, dtype=torch.float64))
    aft, axis, swings = (a.double().numpy() for a in (motors.aft_b, motors.axis_b, motors.gimbaled))
    cases = [a.double().expand(instants, *a.shape).numpy() for a in (motors.case_mass, motors.case_cg, motors.case_inertia)]
    grains = [a.numpy() for a in (state.prop_mass, state.prop_cg_z, state.prop_inertia)]
    return [
        (float(grains[0][i].sum()), [
            (MassItem("motor", mass[i, n], aft[n] + along[i, n] * axis[n], np.diag(inertia[i, n][[0, 0, 1]])), swings[n] > 0.5)
            for mass, along, inertia in (cases, grains) for n in range(motors.count)
        ])
        for i in range(instants)
    ]


def _skin(stages: Sequence[Stage], built: BuiltGeometry, *, measured: bool) -> list[tuple[float, float, float, float]]:
    """(aft, fore, E I, kg/m) of the uniform sections of the airframe, tail to nose."""
    if any(stage.cad is not None for stage in stages):
        if not measured:
            raise ValueError("the bending stiffness of a CAD model is not known; measure the first bending frequency and set structure.frequency_hz")
        # Any stiffness will do, and the parts of the model bring the mass.
        length = built.geometry.length
        return [(0.0, length, 1.0, 1e-3 * built.airframe.mass / length)]
    masses = {i.name: i.mass for i in built.items}
    sections = []
    for stage, names in zip(stages, component_names(stages)):
        for c in stage.body:
            cuts = np.linspace(*built.stations[names[c.name]], 2 if c.type == "body_tube" else 9)
            outer = built.geometry.radius(0.5 * (cuts[1:] + cuts[:-1]))
            inner = np.maximum(outer - c.wall_thickness, 0.0) if c.wall_thickness is not None else np.zeros_like(outer)
            area = outer**2 - inner**2
            # The floor only matters for a component declared massless.
            mu = np.maximum(masses[names[c.name]] * area / area.sum() / np.diff(cuts), 1e-6)
            ei = resolve_material(c.material).youngs_modulus * math.pi / 4 * (outer**4 - inner**4)
            sections += zip(cuts[:-1], cuts[1:], ei, mu)
    return sorted(sections)


def _dumbbell(body: MassItem) -> list[tuple[float, float]]:
    """Two point masses with the mass, centre and transverse inertia of a body."""
    if body.mass <= 0.0:
        return []
    half = math.sqrt(body.inertia[0, 0] / body.mass)
    return [(body.cg[2] - half, body.mass / 2), (body.cg[2] + half, body.mass / 2)]
