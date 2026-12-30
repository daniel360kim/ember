r"""Whether a gimbal can hold a rocket: its moment against that of the air, over airspeed.

To first order in the angle of attack ``a`` and the nozzle deflection ``d``, the attitude of a
rising rocket obeys

    I a'' = M_a a - M_d d,    M_a = q S CN_alpha (z_cp - z_cg),    M_d = T (z_cg - z_pivot)

A finless rocket has ``M_a > 0``: the air turns it further away from the wind. Proportional
control, ``d = K a``, turns it back only if ``K > M_a / M_d``, and a nozzle that stops at
``d_max`` only from less than ``a = d_max M_d / M_a``.

``M_a`` grows with the square of the airspeed, which is highest when the burn ends. So every
airspeed is judged with the mass and thrust the rocket has when it first gets that fast, on a
straight climb through still air at sea level.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.constants import G0, P_SL

if TYPE_CHECKING:
    from ..aero import AeroForces
    from .analysis import Design, InstalledMotor

#: Share of the impulse after which a motor counts as dying: it no longer steers, but gives hardly any speed either.
_STEERS = 0.95
_SAMPLES = 160       # times during the burn
_POINTS = 49         # airspeeds in the answer
_SMALL = 1e-4        # rad, to differentiate the CG with respect to the deflection


def steering(design: "Design", aero: "AeroForces") -> dict[str, Any] | None:
    """What the gimbal of ``design`` has to overcome; None without one. ``aero`` belongs to the complete vehicle.

    Raises ValueError for a gimbal whose moving mass the airframe cannot contain.

    Returns:
        ``pivot`` of the gimbal from the tail of the complete vehicle, m; ``speed`` (m/s) with ``aero`` and
        ``gimbal``, the moments in N m per degree of angle of attack and of commanded deflection, the latter about
        the axis for which it is weaker; ``aero`` is positive when it turns the rocket over. ``top_speed`` is where
        the burn ends; None for a motor that is not lit on the pad. Up to there, ``min_gain`` is the smallest
        proportional gain that holds the rocket, degree per degree, ``max_incidence_deg`` the angle of attack
        it can come back from, and ``growth_rate`` (1/s) how fast it falls over without control.
        ``balance_speed`` is where both moments are equal, None when that is far beyond the top speed. ``reach_deg`` is
        the deflection that is left before a stop: less than the limit for a nozzle that leans while its servos stand in
        the middle.
    """
    from ..aero import static_coefficients
    from ..aero.flow import standard_air
    from .analysis import Design

    mount = next((m for m in design.motors if m.mount.gimbal), None)
    if mount is None:
        return None
    pivot = mount.stage_offset + mount.mount.gimbal.pivot
    if mount.stage < len(design.spec.stages) - 1:  # it burns once the stages below are gone
        design = Design(design.spec.model_copy(update={"stages": design.spec.stages[: mount.stage + 1]}), design.folder)
        aero, mount = design.aero(), next(m for m in design.motors if m.name == mount.name)
    burn = _Burn(design, mount)
    air = {k: float(v) for k, v in standard_air(0.0).items()}
    area = design.geometry.ref_area

    def coefficients(speed: np.ndarray, **kw) -> dict[str, np.ndarray]:
        return static_coefficients(aero, speed / air["sound_speed"], 0.0, **kw)

    top = burn.climb(lambda v: 0.5 * air["density"] * v**2 * area * coefficients(v, exhaust_area=burn.exit_area)["ca"])
    top = top if mount.mount.ignition.event == "launch" and top > 0.0 else None

    def moments(speed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cg, gimbal, inertia = burn.at(speed) if top else burn.at(np.full_like(speed, np.inf))
        c = coefficients(speed)
        return 0.5 * air["density"] * speed**2 * area * c["cn_alpha"] * (c["z_cp"] - cg), gimbal, inertia

    far = 4.0 * top if top else 2.0 * air["sound_speed"]
    speed = np.linspace(0.0, far, 100)
    turning, holding, _ = moments(speed)
    missing = turning - holding
    k = int(np.argmax(missing > 0.0))
    balance = float(np.interp(0.0, missing[k - 1 : k + 1], speed[k - 1 : k + 1])) if k else None
    end = far if top is None else 1.6 * top
    if balance is not None:  # show where the lines cross, unless that squeezes the flight into a corner
        end = 1.15 * balance if top is None else min(max(1.15 * balance, 1.3 * top), 2.5 * top)
    speed = np.linspace(0.0, end, _POINTS)
    if top:
        speed = np.union1d(speed, [top])
    turning, holding, inertia = moments(speed)
    degree, gimbal = math.radians(1.0), mount.mount.gimbal
    reach = max(0.0, min(gimbal.limit_deg * travel - abs(zero) for zero, travel in zip(gimbal.zero_deg, gimbal.travel)) / min(gimbal.travel))
    if gimbal.mount.type == "polar":     # between the ends of a rotation of less than half a turn, only part of the tilt points the right way
        low, high = gimbal.mount.range_deg
        reach *= math.cos(math.radians(0.5 * max(0.0, 180.0 - (high - low))))
    answer = {
        "mount": mount.name, "pivot": pivot, "speed": speed, "aero": turning * degree, "gimbal": holding * degree, "reach_deg": reach,
        "top_speed": top, "balance_speed": balance, "min_gain": None, "max_incidence_deg": None, "growth_rate": None,
    }
    if top and (holding > 0.0).all():
        flown = speed <= top
        gain = max(0.0, float((turning / holding)[flown].max()))
        answer["min_gain"] = gain
        answer["max_incidence_deg"] = reach / gain if gain else None
        answer["growth_rate"] = math.sqrt(max(0.0, float((turning / inertia)[flown].max())))
    return answer


class _Burn:
    """Mass, thrust and what the gimbal can do while its motors burn."""

    def __init__(self, design: "Design", mount: "InstalledMotor"):
        import torch

        from ..core.params import EpisodeParams
        from ..dynamics.interfaces import NEVER
        from ..dynamics.mass import MassModel
        from ..geometry import MassItem
        from ..propulsion import MotorBank

        gimbal = mount.mount.gimbal
        pivot = mount.stage_offset + gimbal.pivot
        swinging = MassItem("gimbal", gimbal.moving_mass, np.array([0.0, 0.0, pivot + gimbal.moving_cg]), np.eye(3) * gimbal.moving_inertia)
        bank = MotorBank([(m.mount, m.data) for m in design.motors], [m.stage_offset for m in design.motors])
        model = MassModel(design.built.airframe, bank, pivot, swinging)

        own = np.array([design.motors[i] is mount for i in bank.mount_index])
        together = mount.mount.ignition.event == "launch"
        lit = own | np.array([together and design.motors[i].mount.ignition.event == "launch" for i in bank.mount_index])
        self.time = np.linspace(0.0, mount.data.burn_time, _SAMPLES)
        self.exit_area = float(np.pi * (bank.exit_radius.numpy()[lit] ** 2).sum())

        time = torch.as_tensor(self.time).unsqueeze(1)
        ep = EpisodeParams.nominal(_SAMPLES, dtype=torch.float64)
        ignition = torch.as_tensor(np.where(lit, 0.0, NEVER)).expand(_SAMPLES, -1)
        motors = bank.sample(time, ignition, torch.full_like(time, P_SL), ep)
        state, turned = (model(motors, torch.tensor([[dx, 0.0]], dtype=torch.float64).expand(_SAMPLES, 2), ep)[0] for dx in (0.0, _SMALL))
        thrust = motors.thrust.numpy() * bank.axis_b.numpy()[:, 2]
        self.mass, self.cg, self.inertia = state.mass.numpy()[:, 0], state.cg.numpy()[:, 2], state.inertia.numpy()[:, 0, 0]
        self.thrust, steered = thrust.sum(1), thrust[:, own].sum(1)
        # A swinging motor also moves the CG, away from the line of thrust.
        aside = (turned.cg - state.cg).numpy()[:, 0] / _SMALL
        self.gimbal = min(gimbal.travel) * (steered * (self.cg - pivot) - self.thrust * aside)
        impulse = np.append(0.0, np.cumsum(0.5 * (steered[1:] + steered[:-1]) * np.diff(self.time)))
        self.dying = float(np.interp(_STEERS * impulse[-1], impulse, self.time))
        self.liftoff = float(self.time[np.argmax(self.thrust > self.mass * G0)])
        self.speed = np.zeros(_SAMPLES)

    def climb(self, drag) -> float:
        """Airspeed at every sample of a straight climb from rest; returns the highest. ``drag(speeds)`` is in N."""
        free = np.maximum(self.thrust / self.mass - G0, 0.0)
        fastest = float(np.sum(0.5 * (free[1:] + free[:-1]) * np.diff(self.time)))
        nodes = np.linspace(0.0, max(fastest, 1.0), 40)
        against = drag(nodes)
        for i, dt in enumerate(np.diff(self.time)):
            v = self.speed[i]
            push = 0.5 * (self.thrust[i] / self.mass[i] + self.thrust[i + 1] / self.mass[i + 1]) - G0
            self.speed[i + 1] = max(0.0, v + dt * (push - np.interp(v, nodes, against) / self.mass[i]))
        return float(self.speed.max())

    def at(self, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CG, moment of the gimbal per radian and transverse inertia when an airspeed is first reached.

        Beyond the end of the burn, or once the motor dies, they keep the values from just before.
        """
        when = np.interp(speed, np.maximum.accumulate(self.speed), self.time, right=np.inf).clip(self.liftoff, self.dying)
        return tuple(np.interp(when, self.time, q) for q in (self.cg, self.gimbal, self.inertia))
