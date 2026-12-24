"""What can be said about a vehicle without flying it, fast enough to answer while someone types.

The numbers come from the same builders and mass model as a flight, for the complete vehicle
on the pad. Problems that a flight would refuse, such as an unknown motor, become warnings
here so that the rest can still be shown.

What needs torch is imported where it is used: the vehicle list does without it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ..core.constants import G0, P_SL
from ..geometry import TriMesh, build_geometry, component_meshes, component_names
from ..propulsion import MotorData, resolve_motor
from ..spec.vehicle import MotorMount, VehicleSpec
from .configs import reason

if TYPE_CHECKING:
    from ..aero import AeroDatabase, AeroForces

#: Mach number at which the centre of pressure is quoted; the same as in OpenRocket's design view.
QUOTED_MACH = 0.3

#: Display colour of a component that has none of its own.
COLORS = {
    "nose_cone": "#d9dde3", "body_tube": "#eceff3", "transition": "#d9dde3", "fin_set": "#f2703a", "launch_lug": "#9aa3af",
    "rail_buttons": "#5b6470", "protuberance": "#9aa3af", "inner_tube": "#c9a77c", "bulkhead": "#b98d56", "mass": "#3f8f6b",
    "parachute": "#e0484d", "streamer": "#e0484d", "motor": "#3a3f47", "cad_part": "#c5cad3",
}
INTERNAL = {"inner_tube", "bulkhead", "mass", "parachute", "streamer", "motor"}


@dataclass
class InstalledMotor:
    """The motors of one mount; a cluster has ``len(mount.positions)`` of them."""

    name: str                   # of the mount, unique in the vehicle
    mount: MotorMount
    data: MotorData
    stage: int                  # index, uppermost first
    stage_offset: float         # m, station of its aft end

    @property
    def count(self) -> int:
        return len(self.mount.positions)

    @property
    def aft(self) -> float:
        return self.stage_offset + self.mount.station

    @property
    def loaded_cg(self) -> float:
        d = self.data
        return self.aft + (d.case_mass * d.case_cg + d.prop_mass[0] * d.prop_cg[0]) / d.total_mass


class Design:
    """A vehicle with all its stages, built from its specification.

    Args:
        folder: where relative file names in the specification start from.
    """

    def __init__(self, spec: VehicleSpec, folder: Path):
        self.spec, self.folder = spec, folder
        self.built = build_geometry(spec.stages, base_dir=folder)
        self.geometry = self.built.geometry
        self.warnings = list(self.built.warnings)
        self.database_problem: str | None = None  # why the aerodynamic database is left out; known once ``aero`` was called
        self.motors: list[InstalledMotor] = []
        for k, (stage, names, offset) in enumerate(zip(spec.stages, component_names(spec.stages), self.built.stage_offsets)):
            for mount in stage.motors:
                try:
                    self.motors.append(InstalledMotor(names[mount.name], mount, resolve_motor(mount.motor, folder), k, offset))
                except (LookupError, OSError, ValueError) as e:
                    self.warnings.append(f"{names[mount.name]!r} has no motor: {reason(e)}")

    @property
    def liftoff_mass(self) -> float | None:
        """kg; None while the motor of some mount is not known."""
        if len(self.motors) < sum(len(stage.motors) for stage in self.spec.stages):
            return None
        return self.built.airframe.mass + sum(m.count * m.data.total_mass for m in self.motors)

    def aero(self) -> "AeroForces":
        """The aerodynamic model that flies, except that a database of another shape is left out."""
        from ..aero import AeroDatabase, build_aero

        if self.spec.aero.database:
            try:
                return build_aero(self.geometry, self.spec.aero, AeroDatabase.load((self.folder / self.spec.aero.database).resolve()))
            except (OSError, ValueError, LookupError, TypeError) as e:
                self.database_problem = "there is no such file" if isinstance(e, FileNotFoundError) else str(e)
                self.warnings.append(f"the aerodynamic database {self.spec.aero.database} is left out: {self.database_problem}")
        return build_aero(self.geometry, self.spec.aero)

    # -- answers ------------------------------------------------------------------------

    def analysis(self) -> dict[str, Any]:
        from ..aero import centre_doubt, geometry_key, static_coefficients
        from ..sim.dispersion import usual_spreads

        g, aero = self.geometry, self.aero()
        cp = float(static_coefficients(aero, QUOTED_MACH, 0.0)["z_cp"])
        loaded, empty = self._mass_states()
        computed = self._computed_masses()
        propellant = sum(m.count * m.data.propellant_mass for m in self.motors)
        thrust = sum(m.count * m.data.average_thrust * math.cos(math.radians(m.mount.cant_deg)) for m in self.motors if m.mount.ignition.event == "launch")
        return {
            "length": g.length, "diameter": g.ref_diameter, "ref_area": g.ref_area, "geometry": geometry_key(g),
            "mass": {"total": loaded.mass, "dry": loaded.mass - propellant, "propellant": propellant},
            "cg": {"loaded": loaded.cg, "empty": empty.cg},
            "cp": cp,
            "stability": {"loaded": (loaded.cg - cp) / g.ref_diameter, "empty": (empty.cg - cp) / g.ref_diameter,
                          "doubt": None if self.spec.aero.cp_override is not None else centre_doubt(g)},
            "inertia": {"loaded": loaded.inertia, "empty": empty.inertia},
            "thrust_to_weight": thrust / (loaded.mass * G0) if thrust else None,
            "motors": [
                {"mount": m.name, "count": m.count, "name": m.data.name, "impulse": m.data.total_impulse, "average_thrust": m.data.average_thrust,
                 "burn_time": m.data.burn_time, "class": m.data.impulse_class, "diameter": m.data.diameter, "length": m.data.length, "mass": m.data.total_mass}
                for m in self.motors
            ],
            "items": [{"name": i.name, "kind": i.kind, "mass": i.mass, "cg": i.cg[2], "computed": computed.get(i.name)} for i in self.built.items]
            + [{"name": m.name, "kind": "motor", "mass": m.count * m.data.total_mass, "cg": m.loaded_cg, "computed": None} for m in self.motors],
            "stations": {**self.built.stations, **{m.name: (m.aft, m.aft + m.data.length) for m in self.motors}},
            "steering": self._steering(aero), "spreads": usual_spreads(g),
            "aero_database": {"file": self.spec.aero.database, "problem": self.database_problem} if self.spec.aero.database else None,
            "warnings": self.warnings,
        }

    def _computed_masses(self) -> dict[str, float]:
        """What the components that were weighed would have from their size and material, to compare with. Not for CAD stages."""
        def computed(components: Sequence[Any]) -> list[Any]:
            return [c.model_copy(update={"mass_override": None}) for c in components]

        weighed = {names[c.name] for stage, names in zip(self.spec.stages, component_names(self.spec.stages)) for c in [*stage.body, *stage.parts] if c.mass_override is not None}
        if not weighed or any(stage.cad for stage in self.spec.stages):
            return {}
        stages = [stage.model_copy(update={"body": computed(stage.body), "parts": computed(stage.parts)}) for stage in self.spec.stages]
        return {i.name: i.mass for i in build_geometry(stages).items if i.name in weighed}

    def _steering(self, aero: "AeroForces") -> dict[str, Any] | None:
        from .steering import steering

        gimbaled = [m.name for m in self.motors if m.mount.gimbal]
        if len(gimbaled) > 1:
            self.warnings.append(f"only one motor mount can have a gimbal in flight, but {', '.join(map(repr, gimbaled))} have one")
        try:
            return steering(self, aero)
        except ValueError as e:
            self.warnings.append(f"{gimbaled[0]!r}: {e}")
            return None

    def _mass_states(self) -> tuple["_MassState", "_MassState"]:
        """With full motors and with every motor burned out."""
        import torch

        from ..core.params import EpisodeParams
        from ..dynamics.interfaces import NEVER
        from ..dynamics.mass import MassModel
        from ..propulsion import MotorBank

        airframe = self.built.airframe
        if not self.motors:
            bare = _MassState(airframe.mass, airframe.cg[2], np.diag(airframe.inertia))
            return bare, bare
        bank = MotorBank([(m.mount, m.data) for m in self.motors], [m.stage_offset for m in self.motors])
        model = MassModel(airframe, bank)
        ep = EpisodeParams.nominal(1, dtype=torch.float64)
        zero = torch.zeros(1, 1, dtype=torch.float64)
        states = []
        for ignition in (NEVER, -NEVER):
            motors = bank.sample(zero, torch.full((1, bank.count), ignition, dtype=torch.float64), zero + P_SL, ep)
            state, _ = model(motors, torch.zeros(1, 2, dtype=torch.float64), ep)
            states.append(_MassState(float(state.mass), float(state.cg[0, 2]), state.inertia[0].diagonal().numpy()))
        return states[0], states[1]

    def meshes(self) -> tuple[dict[str, TriMesh], dict[str, dict[str, Any]]]:
        """Surface and appearance of every component by name."""
        details = {name: {"type": "cad_part", "internal": False, "color": COLORS["cad_part"], "opacity": 1.0} for name in self.built.cad_parts}
        for stage, names in zip(self.spec.stages, component_names(self.spec.stages)):
            for c in [*stage.body, *stage.parts, *stage.motors]:
                kind = getattr(c, "type", "motor")
                details[names[c.name]] = {
                    "type": kind, "internal": kind in INTERNAL, "color": getattr(c, "color", None) or COLORS[kind],
                    "opacity": 0.35 if getattr(c, "material", None) in ("acrylic", "polycarbonate") else 1.0,
                }
        return component_meshes(self.spec.stages, self.built), details

    def coefficients(self, machs: Sequence[float], alphas_deg: Sequence[float], *, altitude: float = 0.0, power_on: bool = False,
                     database: "AeroDatabase | None" = None) -> dict[str, np.ndarray]:
        """Aerodynamic coefficients in the convention of ``aero.database``, each indexed [mach][alpha].

        ``ca_friction``, ``ca_pressure`` and ``ca_base`` split the axial force of the built-in model
        the way it adds them up: friction goes with ``V u`` and pressure with ``u^2``, where ``u`` is
        the axial velocity. They are blank for flow from behind.

        Args:
            database: samples to blend in instead of those the specification names.
        """
        from ..aero import build_aero, drag_breakdown, static_coefficients

        aero = self.aero() if database is None else build_aero(self.geometry, self.spec.aero, database)
        exhaust = sum(m.count * 0.25 * math.pi * (m.mount.nozzle_exit_diameter or m.data.exit_diameter) ** 2 for m in self.motors) if power_on else 0.0
        mach, alpha = np.asarray(machs, float), np.radians(alphas_deg)
        c = static_coefficients(aero, mach[:, None], alpha[None, :], altitude=altitude, exhaust_area=exhaust)
        series = {k: c[k] for k in ("ca", "cn", "cm", "cn_alpha")}
        series["cp"] = c["z_cp"]
        parts = drag_breakdown(aero, mach, altitude=altitude, exhaust_area=exhaust).values()
        ahead = np.where(np.cos(alpha) > 0, np.cos(alpha), np.nan)
        for kind, power in (("friction", 1), ("pressure", 2), ("base", 2)):
            series[f"ca_{kind}"] = np.outer(sum(p[kind] for p in parts), ahead**power)
        return series


@dataclass
class _MassState:
    mass: float                 # kg
    cg: float                   # m, station
    inertia: np.ndarray         # (3,) kg m^2 about the CG: xx, yy, zz
