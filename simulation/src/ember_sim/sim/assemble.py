"""The control loop of a vehicle, put together from its specification."""

from __future__ import annotations

from ..control.base import Controller
from ..control.guidance import build_guidance
from ..estimation.base import Estimator, TruthEstimator
from ..estimation.ekf import EkfEstimator
from ..estimation.mahony import MahonyEstimator
from ..estimation.noisy import NoisyEstimator
from ..sensors.avionics import AvionicsSensors
from ..sensors.base import IdealSensors, SensorSuite
from ..spec.control import EstimatorSpec, GuidanceSpec
from .loop import ActuatorChain, ClosedLoop
from .vehicle import Vehicle


def build_loop(
    vehicle: Vehicle,
    *,
    estimator: EstimatorSpec,
    guidance: GuidanceSpec,
    controller: Controller | None,
    dt: float | None = None,
) -> ClosedLoop:
    """Sensors, estimator, guidance, controller and actuator chain of the full stack on the pad.

    A perfect estimator gets perfect sensors, every other one those of the vehicle's avionics.

    Args:
        controller: None for a loop whose commands come from outside, as in training.
        dt: control period, s; None takes it from ``avionics.control_rate``.

    Returns:
        A loop in the precision and on the device the plant has now. If the vehicle moves later,
        move the loop too. ``controller`` becomes part of the loop and moves with it.
    """
    avionics = vehicle.spec.avionics
    dt = 1 / avionics.control_rate if dt is None else dt
    if guidance.type == "return_to_pad" and estimator.type == "mahony":
        raise ValueError("guidance 'return_to_pad' needs the horizontal position, which the 'mahony' estimator does not have; use the 'ekf' estimator")
    chain = ActuatorChain(vehicle.gimbal, channels=vehicle.plant.controls.dim, dt=dt, compute_delay=avionics.compute_delay)
    sensors, navigation = _navigation(vehicle, estimator, dt)
    loop = ClosedLoop(sensors=sensors, estimator=navigation, guidance=build_guidance(guidance), chain=chain, controller=controller)
    like = vehicle.plant.mass.air_mass
    return loop.to(device=like.device, dtype=like.dtype)


def _navigation(vehicle: Vehicle, spec: EstimatorSpec, dt: float) -> tuple[SensorSuite, Estimator]:
    if spec.type == "truth":
        return IdealSensors(), TruthEstimator()
    avionics = vehicle.spec.avionics
    # Stations of the avionics count from the aft end of the uppermost stage, the first one listed.
    station = None if avionics.station is None else vehicle.configurations[0].built.stage_offsets[0] + avionics.station
    sensors = AvionicsSensors(avionics, dt=dt, station=station)
    if spec.type == "noisy":
        return sensors, NoisyEstimator()
    steps = _steps(spec, dt)
    if spec.type == "mahony":
        return sensors, MahonyEstimator(dt=dt, steps=steps)
    return sensors, EkfEstimator(avionics, dt=dt, steps=steps)


def _steps(spec: EstimatorSpec, dt: float) -> int:
    """Filter updates per control tick."""
    if spec.rate is None:
        return 1
    if spec.rate * dt < 1 - 1e-6:
        raise ValueError(f"the estimator cannot run at {spec.rate:g} Hz, slower than the control loop at {1 / dt:g} Hz; raise estimator.rate or leave it blank")
    return round(spec.rate * dt)
