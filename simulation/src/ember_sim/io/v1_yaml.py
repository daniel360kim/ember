"""Vehicle YAML files, in the current schema or in that of the v1 prototype.

    spec = load_vehicle("configs/vehicles/atlas.yaml")     # finds out which schema it is
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..spec.base import read_yaml
from ..spec.vehicle import SCHEMA, BodyTube, Gimbal, MeasuredMass, MotorMount, MotorRef, NoseCone, Stage, ThrustCurve, VehicleSpec


def load_vehicle(path: str | Path) -> VehicleSpec:
    """Read a vehicle file in either schema."""
    data = _read(path)
    if "vehicle_mass_dry" in data:
        return _from_v1(data, Path(path).stem)
    if "stages" in data:
        return VehicleSpec.model_validate(data)
    raise ValueError(f"{path} is not a vehicle file: it has neither 'stages' (schema {SCHEMA}) nor 'vehicle_mass_dry' (v1)")


def load_v1(path: str | Path) -> VehicleSpec:
    """Read a v1 vehicle file, such as ``simulation/legacy/configs/vehicles/atlas.yaml``.

    Geometry, bench measurements, motor and gimbal carry over number by number. The hand-set
    aerodynamic coefficients and centre of pressure do not, because the current model computes
    them from the shape; they are kept under ``metadata["v1"]``. v1 burned the motor from the
    inside out around a fixed CG, whereas an F15 is an end burner and is modelled as one here.
    """
    return _from_v1(_read(path), Path(path).stem)


def _read(path: str | Path) -> dict[str, Any]:
    data = read_yaml(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a vehicle file: expected named fields at the top level")
    return data


def _from_v1(data: dict[str, Any], name: str) -> VehicleSpec:
    try:
        nose, tube, motor, gimbal = (data[k] for k in ("nose_cone", "body_tube", "motor", "gimbal"))
        cg, inertia, at = data["cg_airframe"], data["mmoi_airframe"], motor["location"]
        stage = Stage(
            body=[
                NoseCone(name="nose", shape=nose["type"], length=nose["length"], diameter=2 * nose["radius"]),
                BodyTube(name="tube", length=tube["length"], diameter=2 * tube["radius"]),
            ],
            measured=MeasuredMass(
                mass=data["vehicle_mass_dry"], cg=(cg["x"], cg["y"], cg["z"]), inertia=(inertia["Ixx"], inertia["Iyy"], inertia["Izz"]),
            ),
            motors=[MotorMount(
                motor=_motor(motor), positions=[(at["x"], at["y"])],
                station=round(at["z"] - 0.5 * motor["length"], 9),  # v1 located the motor by its centre
                gimbal=Gimbal(
                    pivot=gimbal["gimbal_location"]["z"], limit_deg=gimbal["angle_limit_deg"], time_constant=gimbal["tau"],
                    model="first_order", rate_limit_deg_s=None,
                ),
            )],
        )
        return VehicleSpec(name=name.capitalize(), stages=[stage], metadata={"v1": {"aero": data["aero"], "cp": data["cp"]}})
    except KeyError as e:
        raise ValueError(f"v1 vehicle file {name!r} lacks the field {e}") from None


def _motor(m: dict[str, Any]) -> MotorRef:
    """The motor v1 flew: the thrust curve of an Estes F15, with the masses and sizes of the file.

    That is the F15 of the motor library as long as nobody changed the numbers.
    """
    from ..propulsion.library import MotorLibrary  # loads torch

    f15 = MotorLibrary().find("Estes F15")
    given = [m["propellant_mass"], m["total_mass"], 2 * m["total_radius"], m["length"], m["total_impulse"]]
    if np.allclose(given, [f15.propellant_mass, f15.total_mass, f15.diameter, f15.length, f15.total_impulse], rtol=1e-3, atol=0.0):
        return "Estes F15"
    return ThrustCurve(
        name="F15, modified", time=f15.time.tolist(), thrust=(f15.thrust * m["total_impulse"] / f15.total_impulse).tolist(),
        propellant_mass=m["propellant_mass"], total_mass=m["total_mass"], diameter=2 * m["total_radius"], length=m["length"],
        propellant_diameter=2 * m["propellant_radius"], burn="end",
    )
