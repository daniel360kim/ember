"""A flight log to try a calibration with, for whoever has not flown yet.

    log = example_log(ExampleSpec(vehicle=vehicle))
    log.name, log.data                  # "Atlas simulated.bin", what its flight computer would have written
    simulated(path)                     # what a log made here says about itself; None for any other one

The flight is simulated, but with a rocket that differs from its file about as much as real ones do, in ways that are known. So
everybody can see whether a calibration finds them. The instruments are those of the vehicle file, with their noise, their lag and
their rates. A steered rocket leaves the log of the Ember flight computer, any other one the table that an altimeter exports.

Nobody shall take it for a real flight some day. The log therefore says what it is and what was different about the rocket: in
comments above the table, or behind the last record, where nobody looks for another one.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from ..core.constants import G0
from ..spec import CalibrationSpec, DispersionSpec, EnvironmentSpec, EstimatorSpec, LaunchSpec, LqrSpec, MissionSpec, NoController, PidSpec, SimulationSpec, Turbulence, VehicleSpec
from ..spec.base import F, Spec

if TYPE_CHECKING:
    from ..sim.result import Flight

#: What is different about the rocket and about the wind: each by about its usual spread in core.param_defs.
_ROCKET = {"thrust_scale": 0.95, "burn_time_scale": 1.03, "ca_scale": 1.12}
_NOZZLE = {"gimbal_bias": [math.radians(0.5), math.radians(-0.3)], "gimbal_gain": [1.12, 0.94]}
_WIND = {"wind_offset": [1.0, -0.8, 0.0]}
_GUSTS = 0.4                        # m/s, those of the breeze in the example missions

_ON_THE_PAD = 2.0                   # s that are recorded before the ignition
_SWITCHED_ON = 60.0                 # s before the start of the record; the clock of a flight computer starts then
_FOOT = 0.3048                      # m

_LABEL = "ember.simulated: "
_SEARCHED = 4096                    # bytes at either end of a file that may hold the label


class ExampleSpec(Spec):
    """The flight that an example is made of."""

    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather as a calibration will be told", default_factory=EnvironmentSpec)
    launch: LaunchSpec = F(doc="Rail or pad", default_factory=LaunchSpec)


@dataclass(frozen=True)
class ExampleLog:
    name: str                       # of the file, with a suffix
    data: bytes


def example_log(spec: ExampleSpec, *, base_dir: str | Path | None = None) -> ExampleLog:
    """The log of a flight that differs from what the vehicle file and the weather say.

    Raises:
        ValueError: the rocket cannot be built or does not leave the pad.
    """
    from ..sim.vehicle import find_vehicle

    vehicle, folder = find_vehicle(spec.vehicle, base_dir)
    steered = any(mount.gimbal for stage in vehicle.stages for mount in stage.motors)
    different = _ROCKET | (_NOZZLE if steered else {}) | _WIND
    flight = _fly(spec.model_copy(update={"vehicle": vehicle}), different, steered, folder)
    readings, label = _Readings(flight, vehicle), _LABEL + json.dumps({"vehicle": vehicle.name, "parameters": different})
    name = re.sub(r"[^\w .()+-]", "_", vehicle.name).strip(". ")[:80] or "vehicle"
    return ExampleLog(f"{name} simulated.bin", _flight_computer(readings, label)) if steered else ExampleLog(f"{name} simulated.csv", _altimeter(readings, label))


def example_for(study: CalibrationSpec) -> ExampleLog:
    """The log that a calibration of an example asks for: of its vehicle, from its guide, on its day. ``tools/example_logs.py`` keeps those that are shipped."""
    return example_log(ExampleSpec(vehicle=study.vehicle, environment=study.environment, launch=study.launch))


def _fly(spec: ExampleSpec, different: dict[str, Any], steered: bool, folder: Path) -> "Flight":
    """With the controller of the flight computer, or if its usual gains do not hold this rocket, with one that is made for it."""
    from ..sim.mission import run_mission

    avionics = spec.vehicle.avionics
    mission = MissionSpec(
        vehicle=spec.vehicle, launch=spec.launch, environment=spec.environment.model_copy(update={"turbulence": Turbulence(model="dryden", sigma=_GUSTS)}),
        controller=PidSpec() if steered else NoController(), estimator=EstimatorSpec(type="mahony" if steered else "truth"),
        simulation=SimulationSpec(output_rate=avionics.control_rate if steered else avionics.barometer.rate),
        dispersions=DispersionSpec(parameters={name: {"distribution": "fixed", "low": value} for name, value in different.items()}),
    )
    flight = run_mission(mission, base_dir=folder).nominal
    if flight.event("liftoff") is None:
        raise ValueError(f"{spec.vehicle.name} does not leave the pad, so there is no flight to make an example of; check motor and mass")
    lost, burnout = flight.event("lost_control"), flight.event("burnout")
    if steered and lost is not None and (burnout is None or lost.time < burnout.time):      # after burnout nothing can hold it
        flight = run_mission(mission.model_copy(update={"controller": LqrSpec()}), base_dir=folder).nominal
    return flight


def simulated(path: Path) -> dict[str, Any] | None:
    """``{vehicle, parameters}`` of a log that was made here: the name of the vehicle and the episode parameters that were not nominal."""
    with open(path, "rb") as f:
        start = f.read(_SEARCHED)
        f.seek(max(0, path.stat().st_size - _SEARCHED))
        ends = start + b"\n" + f.read()
    if (found := re.search(re.escape(_LABEL.encode()) + rb"(\{[^\r\n]*\})", ends)) is None:
        return None
    try:
        label = json.loads(found[1])
    except ValueError:
        return None
    return label if isinstance(label.get("vehicle"), str) and isinstance(label.get("parameters"), dict) else None


# --- instruments ----------------------------------------------------------------------------------


class _Readings:
    """What the sensors of the vehicle file show of a flight, at regular intervals from before the ignition on."""

    def __init__(self, flight: "Flight", vehicle: VehicleSpec):
        self.flight, self.avionics, self._rng = flight, vehicle.avionics, np.random.default_rng(0)
        self.step = float(np.median(np.diff(flight.time)))
        self.time = np.arange(-_ON_THE_PAD, flight.time[-1], self.step)         # s since the ignition command

    def true(self, channel: str) -> np.ndarray:
        """(T,) or (T, n) what the simulator says; on the pad what it says in the beginning."""
        values = np.nan_to_num(self.flight.data[channel])
        columns = [np.interp(self.time, self.flight.time, column) for column in values.reshape(len(values), -1).T]
        return np.column_stack(columns) if values.ndim > 1 else columns[0]

    def quaternion(self) -> np.ndarray:
        q = self.true("quaternion")
        return q / np.linalg.norm(q, axis=1, keepdims=True)

    def _noisy(self, values: np.ndarray, size: float) -> np.ndarray:
        return values + size * self._rng.standard_normal(values.shape)

    def gyroscope(self) -> np.ndarray:
        """(T, 3) rad/s"""
        return self._noisy(self.true("omega"), self.avionics.imu.gyro_noise_density * math.sqrt(self.avionics.imu.bandwidth))

    def accelerometer(self) -> np.ndarray:
        """(T, 3) m/s^2 in body axes, at the centre of gravity"""
        import torch

        from ..core.math3d import quat_rotate_inv

        felt = quat_rotate_inv(torch.as_tensor(self.quaternion()), torch.as_tensor(self.true("acceleration") + [0.0, 0.0, G0])).numpy()
        return self._noisy(felt, self.avionics.imu.accel_noise_density * math.sqrt(self.avionics.imu.bandwidth))

    def barometer(self) -> np.ndarray:
        """(T,) Pa. The sensor delivers fewer samples than there are readings; the last one stands until there is a new one."""
        from scipy.signal import lfilter

        sensor, pressure = self.avionics.barometer, self.true("pressure")
        new = 1.0 - math.exp(-self.step / sensor.time_constant) if sensor.time_constant > 0.0 else 1.0
        trailing = lfilter([new], [1.0, new - 1.0], pressure, zi=[(1.0 - new) * pressure[0]])[0]
        held = max(1, round(1.0 / (sensor.rate * self.step)))
        return self._noisy(trailing, sensor.noise)[np.arange(len(pressure)) // held * held]


def _altimeter(r: _Readings, label: str) -> bytes:
    """Feet and g, as most altimeters for model rockets have them."""
    from ..sysid.flightlog import standard_altitude

    pressure = r.barometer()
    altitude = standard_altitude(pressure, float(np.median(pressure[:10])), "standard") / _FOOT
    rows = zip(r.time - r.time[0], altitude, r.accelerometer()[:, 2] / G0)
    lines = [f"# Not a real flight. Simulated with Ember, to try a calibration with.\n# {label}", "Time (s),Altitude (ft),Accel (G)", *(f"{t:.3f},{h:.1f},{a:.3f}".replace("-0.0,", "0.0,") for t, h, a in rows)]
    return ("\n".join(lines) + "\n").encode()


def _flight_computer(r: _Readings, label: str) -> bytes:
    """The records of sd_logger.h, with the attitude from the filter of the firmware."""
    from ..sysid import ember_records as layout

    gyro, accel, command = r.gyroscope(), r.accelerometer(), r.true("gimbal_command")
    quaternion = _attitude(gyro, accel, r.quaternion()[0], r.step)
    n = len(r.time)
    records = np.zeros(n, layout.SD_RECORD)
    records["magic"], records["seq"] = layout.SD_MAGIC, np.arange(n) % 65536
    records["t_us"] = np.round((r.time - r.time[0] + _SWITCHED_ON) * 1e6)
    records["accel"] = np.clip(np.round(accel / layout.ACCELEROMETER_STEP), -32768, 32767)
    records["gyro"] = np.clip(np.round(gyro / layout.GYRO_STEP), -32768, 32767)
    records["quaternion"] = np.round(np.where(quaternion[:, 3:] < 0.0, -1.0, 1.0) * quaternion[:, :3] * layout.QUATERNION_SCALE)
    records["pressure"] = r.barometer()
    records["gimbal"] = np.round(np.column_stack([-command[:, 0], command[:, 1]]) / layout.ANGLE_STEP)
    phases = [("liftoff", "BOOST"), ("burnout", "COAST"), ("apogee", "APOGEE"), ("deploy", "DESCENT"), ("landing", "LANDED")]
    records["state"] = layout.STATES.index("ARMED")
    for event, state in phases:
        if (e := r.flight.event(event)) is not None:
            records["state"][r.time >= e.time] = layout.STATES.index(state)
    # A record begins with the letters EL. They must not appear behind the last one.
    return records.tobytes() + f"\n{label}\n".replace("EL", "E\\u004c").encode()


def _attitude(gyro: np.ndarray, accel: np.ndarray, start: np.ndarray, step: float) -> np.ndarray:
    """(T, 4) scalar-last. The filter gets the rates less their mean on the pad, as main.cpp does it."""
    import torch

    from ..estimation.mahony import mahony_step

    still = max(1, round(0.5 * _ON_THE_PAD / step))
    up, quat, out = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64), torch.as_tensor(start)[None], []
    for g, a in zip(torch.as_tensor(gyro - gyro[:still].mean(axis=0))[:, None], torch.as_tensor(accel)[:, None]):
        quat = mahony_step(quat, g, a, up, step)
        out.append(quat[0].numpy())
    return np.array(out)
