"""Controllers, estimators and guidance, as data.

Gains use nozzle radians per body radian (or rad/s), so they read as "degrees of gimbal per
degree of tilt" and match the firmware's PID directly.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, field_validator

from .base import METRES, F, Spec


class NoController(Spec):
    type: Literal["none"] = "none"


class PidSpec(Spec):
    """Per-axis attitude PID, the structure that runs on the flight computer."""

    type: Literal["pid"] = "pid"
    kp: float = F(0.8, "Nozzle angle per tilt angle", ge=0)
    ki: float = F(0.1, "Nozzle angle per tilt angle per second", unit="1/s", ge=0)
    kd: float = F(0.15, "Nozzle angle per body rate", unit="s", ge=0)
    integral_limit_deg: float = F(2.0, "Clamp on the integral contribution", unit="deg", ge=0)
    schedule: Literal["none", "authority"] = F("none", "'authority' rescales gains by thrust times lever arm over inertia as the motor burns")


class LqrSpec(Spec):
    """Time-varying LQR from the linearised plant along the nominal flight."""

    type: Literal["lqr"] = "lqr"
    tilt_max_deg: float = F(2.0, "Acceptable tilt error (Bryson weight)", unit="deg", gt=0)
    rate_max_deg_s: float = F(30.0, "Acceptable body rate", unit="deg/s", gt=0)
    integral_max_deg_s: float = F(3.0, "Acceptable integrated tilt error; 0 disables integral action", unit="deg s", ge=0)
    gimbal_max_deg: float = F(3.0, "Acceptable deflection", unit="deg", gt=0)
    knots: int = F(40, "Linearisation points along the burn", ge=2, le=400)
    include_actuator: bool = F(True, "Model the servo lag in the design")


class MpcSpec(Spec):
    """Linear time-varying model-predictive control with deflection and rate limits."""

    type: Literal["mpc"] = "mpc"
    horizon: int = F(25, "Steps", ge=2, le=200)
    dt: float = F(0.02, "Step", unit="s", gt=0)
    tilt_max_deg: float = F(2.0, "Acceptable tilt error", unit="deg", gt=0)
    rate_max_deg_s: float = F(30.0, "Acceptable body rate", unit="deg/s", gt=0)
    gimbal_max_deg: float = F(3.0, "Acceptable deflection", unit="deg", gt=0)
    iterations: int = F(30, "Solver iterations per control step", ge=1, le=500)
    disturbance_bandwidth: float = F(2.0, "How fast it learns what a crooked nozzle or a steady wind does; more of it costs delay margin, 0 learns nothing",
                                     unit="rad/s", ge=0, advanced=True)


class MppiSpec(Spec):
    """Sampling-based predictive control on the full nonlinear model."""

    type: Literal["mppi"] = "mppi"
    samples: int = F(256, "Rollouts per control step", ge=8)
    horizon: int = F(20, "Steps", ge=2)
    dt: float = F(0.03, "Step", unit="s", gt=0)
    noise_deg: float = F(1.5, "Exploration noise", unit="deg", gt=0)
    temperature: float = F(0.05, "Softmin temperature relative to the cost spread", gt=0)
    tilt_max_deg: float = F(2.0, "Acceptable tilt error", unit="deg", gt=0)
    rate_max_deg_s: float = F(30.0, "Acceptable body rate", unit="deg/s", gt=0)
    gimbal_max_deg: float = F(3.0, "Acceptable deflection", unit="deg", gt=0)
    disturbance_bandwidth: float = F(2.0, "How fast it learns what a crooked nozzle or a steady wind does; more of it costs delay margin, 0 learns nothing",
                                     unit="rad/s", ge=0, advanced=True)


class IndiSpec(Spec):
    """Incremental nonlinear dynamic inversion: uses measured angular acceleration instead of a model of the airframe."""

    type: Literal["indi"] = "indi"
    attitude_bandwidth: float = F(1.65, "Attitude loop bandwidth", unit="rad/s", gt=0)
    rate_bandwidth: float = F(8.0, "Rate loop bandwidth", unit="rad/s", gt=0)
    filter_hz: float = F(21.0, "Angular-acceleration filter cut-off", unit="Hz", gt=0)


class PolicySpec(Spec):
    """A trained network."""

    type: Literal["policy"] = "policy"
    checkpoint: str = F(..., "Path to a .pt checkpoint, or a run id")


class FirmwareSpec(Spec):
    """The flight computer's own C++ code, compiled for this machine: its controller, and the state machine that releases the parachute."""

    type: Literal["firmware"] = "firmware"
    source: Optional[str] = F(None, "Path to firmware/flight_computer; blank finds it next to the simulation")
    kp: float = F(0.8, "CMD_PID_SET proportional gain", ge=0)
    ki: float = F(0.1, "CMD_PID_SET integral gain", unit="1/s", ge=0)
    kd: float = F(0.15, "CMD_PID_SET derivative gain", unit="s", ge=0)
    policy: Optional[str] = F(None, "Trained policy on board, which steers in place of the PID: a run id, or path to a .pt checkpoint. "
                                    "It flies as the C++ code that an export writes")
    opens_parachute: bool = F(True, "The state machine opens the recovery devices that the vehicle opens at the apogee; "
                                    "otherwise they open as the vehicle file says, and the flight computer is followed until burnout")


ControllerSpec = Annotated[
    Union[NoController, PidSpec, LqrSpec, MpcSpec, MppiSpec, IndiSpec, PolicySpec, FirmwareSpec],
    Field(discriminator="type"),
]


class EstimatorSpec(Spec):
    type: Literal["truth", "noisy", "mahony", "ekf"] = F(
        "truth",
        "truth: perfect state. noisy: perfect attitude, noisy rates. mahony: the firmware's filter. ekf: multiplicative Kalman filter with bias and baro",
    )
    rate: Optional[float] = F(None, "Filter update rate; blank uses the control rate", unit="Hz", gt=0)


class SavedController(Spec):
    """A controller with the settings found for a vehicle: a file in configs/controllers, to be flown and compared."""

    name: str = F(..., "Name")
    vehicle: Optional[str] = F(None, "Vehicle it was designed for; blank if that has no file")
    controller: ControllerSpec = F(..., "Controller")
    estimator: Optional[EstimatorSpec] = F(None, "Navigation filter it was designed with")

    @field_validator("vehicle", mode="before")
    @classmethod
    def _by_name(cls, v: Any) -> Optional[str]:
        """The controller is what is kept here, not a copy of the vehicle."""
        return v if isinstance(v, str) else None


class AttitudeKnot(Spec):
    time: float = F(..., "Seconds after liftoff", unit="s", ge=0)
    tilt_deg: float = F(0.0, "Tilt from vertical", unit="deg", ge=0, le=90)
    azimuth_deg: float = F(0.0, "Compass direction of the tilt", unit="deg")


class GuidanceSpec(Spec):
    type: Literal["vertical", "launch_attitude", "attitude_profile", "return_to_pad"] = F(
        "vertical", "What attitude to hold: straight up, the launch attitude, a schedule, or lean to stay over the pad")
    profile: list[AttitudeKnot] = F(doc="Schedule for 'attitude_profile'", default_factory=list)
    position_gain: float = F(0.01, "Lean per metre of drift, for 'return_to_pad'", unit="rad/m", ge=0, advanced=True)
    velocity_gain: float = F(0.03, "Lean per m/s of drift", unit="rad s/m", ge=0, advanced=True)
    max_lean_deg: float = F(8.0, "Largest commanded lean", unit="deg", ge=0, advanced=True)
