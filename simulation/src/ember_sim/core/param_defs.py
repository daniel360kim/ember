"""Registry of episode parameters (no torch, so specs and forms can import it).

``core.params.EpisodeParams`` stores them; see there for what they are for.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParamDef:
    name: str
    size: int
    nominal: float
    unit: str
    group: str
    doc: str
    #: usual limits (low, high); of what depends on the shape, those of a rocket of 76 mm with fins on a tube (see ``sim.dispersion.usual_spreads``)
    spread: tuple[float, float]
    #: the most that the simulator has room for, if there is such a limit
    largest: float | None = None


PARAMS: tuple[ParamDef, ...] = (
    # --- propulsion
    ParamDef("thrust_scale", 1, 1.0, "x", "motor", "Multiplies thrust and total impulse at constant burn time", (0.95, 1.05)),
    ParamDef("burn_time_scale", 1, 1.0, "x", "motor", "Stretches the burn at constant total impulse (thrust is divided by it)", (0.95, 1.05)),
    ParamDef("ignition_delay", 1, 0.0, "s", "motor", "Extra delay between the ignition command and first thrust", (0.0, 0.1)),
    ParamDef("propellant_mass_scale", 1, 1.0, "x", "motor", "Multiplies loaded propellant mass", (0.98, 1.02)),
    ParamDef("thrust_misalign", 2, 0.0, "rad", "motor", "Thrust axis angular misalignment (toward body +x, +y)", (-0.0087, 0.0087)),
    ParamDef("thrust_offset", 2, 0.0, "m", "motor", "Lateral offset of the thrust line of action (x, y)", (-0.001, 0.001)),
    # --- gimbal
    ParamDef("gimbal_bias", 2, 0.0, "rad", "gimbal", "Zero offset of the TVC linkage (x, y)", (-0.0087, 0.0087)),
    ParamDef("gimbal_gain", 2, 1.0, "x", "gimbal", "Linkage gain error: achieved / commanded deflection", (0.9, 1.1)),
    ParamDef("gimbal_tau_scale", 1, 1.0, "x", "gimbal", "Multiplies the actuator time constant", (0.7, 1.4)),
    ParamDef("gimbal_rate_scale", 1, 1.0, "x", "gimbal", "Multiplies the actuator rate limit", (0.6, 1.1)),
    ParamDef("gimbal_backlash", 1, 0.0, "rad", "gimbal", "Extra peak-to-peak free play in the linkage", (0.0, 0.0052)),
    ParamDef("control_delay", 1, 0.0, "s", "gimbal", "Extra transport delay from command to servo; a longer one belongs into command_delay of the gimbal", (0.0, 0.02), largest=0.05),
    # --- mass
    ParamDef("dry_mass_scale", 1, 1.0, "x", "mass", "Multiplies airframe mass (inertia scales with it)", (0.97, 1.03)),
    ParamDef("cg_offset", 3, 0.0, "m", "mass", "Airframe CG shift in body axes", (-0.003, 0.003)),
    ParamDef("inertia_scale", 3, 1.0, "x", "mass", "Multiplies the airframe principal inertias (xx, yy, zz)", (0.9, 1.1)),
    # --- aerodynamics
    ParamDef("ca_scale", 1, 1.0, "x", "aero", "Multiplies axial force (drag)", (0.9, 1.1)),
    ParamDef("cn_scale", 1, 1.0, "x", "aero", "Multiplies normal force", (0.9, 1.1)),
    ParamDef("cp_shift", 1, 0.0, "m", "aero", "Shifts the centre of pressure toward the nose", (-0.02, 0.02)),
    ParamDef("damping_scale", 1, 1.0, "x", "aero", "Multiplies rate-dependent aerodynamic moments", (0.7, 1.3)),
    ParamDef("roll_moment_bias", 1, 0.0, "-", "aero", "Constant roll moment coefficient (fin misalignment, asymmetry)", (-0.001, 0.001)),
    # --- atmosphere
    ParamDef("density_scale", 1, 1.0, "x", "air", "Multiplies air density", (0.95, 1.05)),
    ParamDef("temperature_offset", 1, 0.0, "K", "air", "Adds to air temperature (speed of sound, viscosity)", (-10.0, 10.0)),
    ParamDef("wind_scale", 1, 1.0, "x", "air", "Multiplies the mean wind profile", (0.0, 1.5)),
    ParamDef("wind_offset", 3, 0.0, "m/s", "air", "Uniform wind added to the profile (east, north, up)", (-3.0, 3.0)),
    ParamDef("turbulence_scale", 1, 1.0, "x", "air", "Multiplies turbulence intensity", (0.0, 1.5)),
    ParamDef("gust_seed", 1, 0.0, "-", "air", "Selects and offsets the turbulence realization, in [0, 1)", (0.0, 1.0)),
    # --- launch
    ParamDef("launch_tilt", 2, 0.0, "rad", "launch", "Rail or pad tilt error about world (x, y)", (-0.0175, 0.0175)),
    # --- recovery
    ParamDef("chute_cd_scale", 1, 1.0, "x", "recovery", "Multiplies parachute drag area", (0.85, 1.15)),
    ParamDef("deploy_delay", 1, 0.0, "s", "recovery", "Extra delay on every recovery event", (0.0, 0.5)),
    # --- sensors
    ParamDef("gyro_bias", 3, 0.0, "rad/s", "sensor", "Residual gyro bias after pad calibration", (-0.002, 0.002)),
    ParamDef("gyro_scale_error", 3, 0.0, "-", "sensor", "Gyro scale-factor error", (-0.01, 0.01)),
    ParamDef("accel_bias", 3, 0.0, "m/s^2", "sensor", "Residual accelerometer bias", (-0.2, 0.2)),
    ParamDef("imu_misalign", 3, 0.0, "rad", "sensor", "IMU mounting misalignment (rotation vector)", (-0.0175, 0.0175)),
    ParamDef("baro_bias", 1, 0.0, "Pa", "sensor", "Barometer offset after pad reference", (-20.0, 20.0)),
    ParamDef("sensor_noise_scale", 1, 1.0, "x", "sensor", "Multiplies all sensor white noise", (0.5, 2.0)),
)

PARAM_INDEX: dict[str, ParamDef] = {p.name: p for p in PARAMS}
_SLICES: dict[str, slice] = {}
_n = 0
for _p in PARAMS:
    _SLICES[_p.name] = slice(_n, _n + _p.size)
    _n += _p.size
PARAM_DIM = _n


def param_slice(name: str) -> slice:
    try:
        return _SLICES[name]
    except KeyError:
        raise KeyError(f"unknown episode parameter {name!r}; known: {', '.join(_SLICES)}") from None
