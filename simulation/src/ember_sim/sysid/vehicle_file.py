"""What a calibration changes in the vehicle file.

The parameters of a calibration are relative to the vehicle file that the flight was compared with. Many of them have a place in
it. With the values put there, a simulation repeats the flight without any correction, and the next calibration goes on from them.

    for change in vehicle_changes(vehicle, {"ca_scale": [1.12]}):
        change.path, change.value               # "aero.drag_factor", 1.12

The motor becomes a thrust curve. What has no place is left out: the weather and the lean of the rod belong to that day, and
masses, the side force and the centre of pressure are for a pair of scales or a better drawing to settle.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

from ..geometry.parts import streamer_cd
from ..propulsion.data import MotorData, curve_of

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_FLOWN = ", as flown"
_MOTOR = ("thrust_scale", "burn_time_scale", "propellant_mass_scale")

_add_degrees = lambda old, found: old + math.degrees(found)  # noqa: E731

#: For each field the parameter that is about it, and how the two make the new value.
_Fields = Mapping[str, tuple[str, Callable[[float, float], float]]]
_AERO: _Fields = {"drag_factor": ("ca_scale", operator.mul)}
_GIMBAL: _Fields = {
    "zero_deg": ("gimbal_bias", _add_degrees), "travel": ("gimbal_gain", operator.mul), "time_constant": ("gimbal_tau_scale", operator.mul),
    "rate_limit_deg_s": ("gimbal_rate_scale", operator.mul), "backlash_deg": ("gimbal_backlash", _add_degrees), "command_delay": ("control_delay", operator.add),
}
_TURNING: _Fields = {name: _GIMBAL[name] for name in ("time_constant", "rate_limit_deg_s")}
_CANOPY: _Fields = {"cd": ("chute_cd_scale", operator.mul)}
_TRIGGER: _Fields = {"delay": ("deploy_delay", operator.add)}


@dataclass(frozen=True)
class Change:
    path: str                       # in the vehicle file, such as "stages.0.motors.0.gimbal.travel"
    before: Any                     # what stands there, ready for JSON
    value: Any                      # that belongs there, likewise
    parameters: tuple[str, ...]     # of the calibration that this takes care of


def vehicle_changes(vehicle: "Vehicle", found: Mapping[str, Sequence[float]]) -> Iterator[Change]:
    """What has to stand where in the vehicle file for these episode parameters to be the usual ones.

    Args:
        found: parameters by name, each with all of its components.
    """
    for path, value, parameters in _places(vehicle, found):
        yield Change(path, vehicle.spec.value_at(path), value, parameters)


_Place = tuple[str, Any, tuple[str, ...]]       # path, value and parameters of a change


def _places(vehicle: "Vehicle", found: Mapping[str, Sequence[float]]) -> Iterator[_Place]:
    yield from _numbers("aero", vehicle.spec.aero, _AERO, found)
    installed = iter(vehicle.configurations[0].mounts)
    for s, stage in enumerate(vehicle.spec.stages):
        for m, mount in enumerate(stage.motors):
            place, motor = f"stages.{s}.motors.{m}", next(installed).motor
            if concerned := tuple(name for name in _MOTOR if name in found):
                yield f"{place}.motor", _as_flown(motor, *(found.get(name, [1.0])[0] for name in _MOTOR)), concerned
            if mount.gimbal is not None:
                yield from _numbers(f"{place}.gimbal", mount.gimbal, _GIMBAL, found)
                if mount.gimbal.mount.type == "polar":      # its servos are taken to be off by the same factor
                    yield from _numbers(f"{place}.gimbal.mount", mount.gimbal.mount, _TURNING, found)
        for p, part in enumerate(stage.parts):
            if part.type in ("parachute", "streamer"):
                known = part if part.cd is not None else part.model_copy(update={"cd": streamer_cd(part.length, part.mass / (part.length * part.width))})
                yield from _numbers(f"stages.{s}.parts.{p}", known, _CANOPY, found)
                yield from _numbers(f"stages.{s}.parts.{p}.trigger", part.trigger, _TRIGGER, found)


def _numbers(place: str, owner: Any, fields: _Fields, found: Mapping[str, Sequence[float]]) -> Iterator[_Place]:
    for name, (parameter, combined) in fields.items():
        old = getattr(owner, name)
        if parameter not in found or old is None:       # a servo without a limit has none that could be another one
            continue
        both = isinstance(old, tuple)
        new = [_rounded(combined(a, b)) for a, b in zip(old if both else (old,), found[parameter])]
        yield f"{place}.{name}", new if both else new[0], (parameter,)


def _as_flown(motor: MotorData, thrust: float, burn: float, propellant: float) -> dict[str, Any]:
    """The motor as a thrust curve, with its thrust, burn time and propellant times these factors. A longer burn has the same impulse."""
    curve = curve_of(motor)
    load = curve.propellant_mass * propellant
    return curve.model_copy(update={
        "name": curve.name.removesuffix(_FLOWN) + _FLOWN,
        "time": [_rounded(t * burn) for t in curve.time], "thrust": [_rounded(f * thrust / burn) for f in curve.thrust],
        "propellant_mass": _rounded(load), "total_mass": _rounded(motor.case_mass + load),
    }).model_dump(mode="json")


def _rounded(value: float) -> float:
    return float(f"{value:.6g}")
