"""What a flight log can hold, and in which units.

Names are those of ``sim.result.CHANNELS`` with the component after a dot, as in ``position.east``. Two
things differ. ``altitude`` is the reading of a barometric altimeter that was zeroed on the pad, which is
not the height (``validation.dataset`` explains why); a satellite receiver gives ``position.up``. And
``specific_force`` is what accelerometers feel along the body axes: 1 g at rest with the nose up, zero in
free fall.

The group of a quantity is the instrument behind it.
"""

from __future__ import annotations

from ..core.constants import G0
from ..sim.result import CHANNELS, Channel

BAROMETER, ACCELEROMETER, GYRO, RECEIVER, COMPUTER = "Barometer", "Accelerometer", "Gyroscope", "Satellite receiver", "Flight computer"

_G = dict(display_unit="g", display_scale=1.0 / G0)
_DEG = dict(display_unit=CHANNELS["tilt"].display_unit, display_scale=CHANNELS["tilt"].display_scale)
_DEG_S = dict(display_unit=CHANNELS["omega"].display_unit, display_scale=CHANNELS["omega"].display_scale)

QUANTITIES: dict[str, Channel] = {
    "time": Channel("Time", "s", "Clock"),
    "altitude": Channel("Altitude by barometer", "m", BAROMETER),
    "pressure": Channel("Air pressure", "Pa", BAROMETER, display_unit="hPa", display_scale=0.01),
    "specific_force.x": Channel("Specific force along body x", "m/s^2", ACCELEROMETER, **_G),
    "specific_force.y": Channel("Specific force along body y", "m/s^2", ACCELEROMETER, **_G),
    "specific_force.z": Channel("Specific force along the rocket", "m/s^2", ACCELEROMETER, **_G),
    "load_factor": Channel("Specific force, magnitude", "m/s^2", ACCELEROMETER, **_G),
    "acceleration.up": Channel("Vertical acceleration", "m/s^2", ACCELEROMETER),
    "omega.x": Channel("Rate about body x", "rad/s", GYRO, **_DEG_S),
    "omega.y": Channel("Rate about body y", "rad/s", GYRO, **_DEG_S),
    "omega.z": Channel("Roll rate", "rad/s", GYRO, **_DEG_S),
    "position.east": Channel("Position east of the pad", "m", RECEIVER),
    "position.north": Channel("Position north of the pad", "m", RECEIVER),
    "position.up": Channel("Height above the pad", "m", RECEIVER),
    "latitude": Channel("Latitude", "deg", RECEIVER),
    "longitude": Channel("Longitude", "deg", RECEIVER),
    "vertical_speed": Channel("Vertical speed", "m/s", COMPUTER),
    "speed": Channel("Speed", "m/s", COMPUTER),
    "tilt": Channel("Tilt from vertical", "rad", COMPUTER, **_DEG),
    "quaternion.x": Channel("Attitude quaternion x", "", COMPUTER),
    "quaternion.y": Channel("Attitude quaternion y", "", COMPUTER),
    "quaternion.z": Channel("Attitude quaternion z", "", COMPUTER),
    "quaternion.w": Channel("Attitude quaternion w", "", COMPUTER),
    "gimbal_command.x": Channel("Nozzle command x", "rad", COMPUTER, **_DEG),
    "gimbal_command.y": Channel("Nozzle command y", "rad", COMPUTER, **_DEG),
}

#: A quantity can have a clock of its own, as in the exports of the Featherweight Raven: the column ``time.altitude``.
CLOCK = "time."


class NotALog(ValueError):
    """There is nothing in the file that could be read as a flight log, however its columns are assigned."""


class UnclearColumns(ValueError):
    """There is a table, but nothing says which column is what."""


class NoLaunch(ValueError):
    """There are signals, but none of them shows when the rocket left."""


def check_name(name: str) -> str:
    """Refuse names that mean nothing, for example a misspelt one in ``CalibrationSpec.columns``."""
    if name.removeprefix(CLOCK) not in QUANTITIES:
        raise ValueError(f"{name!r} is not something a log can hold; known are {', '.join(QUANTITIES)}")
    return name
