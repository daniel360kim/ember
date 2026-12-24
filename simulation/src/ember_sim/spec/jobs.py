"""Configurations of the long-running jobs besides flights (``MissionSpec``) and training (``TrainingSpec``)."""

from __future__ import annotations

from typing import Literal, Optional, Union

from .base import METRES, F, Spec
from .control import ControllerSpec, EstimatorSpec, GuidanceSpec, PidSpec
from .environment import EnvironmentSpec, LaunchSpec
from .mission import DispersionSpec
from .vehicle import VehicleSpec


class AeroRunSpec(Spec):
    """Solve the flow around a vehicle at a grid of conditions."""

    name: str = F("aero", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    solver: Literal["panel", "lbm", "euler", "auto", "su2_axisymmetric", "su2_3d"] = F(
        "panel", "Panel method, built-in CFD ('auto' is the Euler solver, lattice Boltzmann an alternative up to Mach 0.3), or external SU2")
    machs: list[float] = F([0.1], "Mach numbers", min_length=1)
    alphas_deg: list[float] = F([0.0, 4.0], "Angles of attack", unit="deg", min_length=1)
    phis_deg: list[float] = F([0.0], "Roll angles of the crossflow plane", unit="deg", min_length=1)
    altitude: float = F(0.0, "Altitude, sets the Reynolds number", unit="m", display=METRES)
    cells_per_diameter: int = F(24, "Built-in CFD resolution across the body", ge=8, le=256)
    max_steps: Optional[int] = F(None, "Iteration limit; blank uses the solver's default", ge=1)
    panels: int = F(2500, "Panel-method surface resolution", ge=200, le=20000)
    turbulence: Literal["sst", "sa", "euler"] = F("sst", "SU2 model")
    refine: float = F(1.0, "SU2 mesh; 2 halves every cell along the skin and in the wake", ge=0.25, le=4)
    ranks: int = F(1, "SU2 MPI ranks", ge=1)
    device: Optional[str] = F(None, "torch device for the built-in solvers; blank picks cuda when present")
    save_database: bool = F(True, "Write an aerodynamic database the flight model can use")


class Contender(Spec):
    name: str = F(..., "Label in the comparison")
    controller: ControllerSpec = F(..., "Controller or trained policy")
    estimator: Optional[EstimatorSpec] = F(None, "Overrides the common estimator")


class EvaluationSpec(Spec):
    """Fly several controllers through identical conditions and compare them."""

    name: str = F("comparison", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather", default_factory=EnvironmentSpec)
    launch: LaunchSpec = F(doc="Rail or pad", default_factory=lambda: LaunchSpec(mode="pad"))
    estimator: EstimatorSpec = F(doc="Navigation filter", default_factory=lambda: EstimatorSpec(type="mahony"))
    guidance: GuidanceSpec = F(doc="Attitude reference", default_factory=GuidanceSpec)
    contenders: list[Contender] = F(..., "Controllers to compare", min_length=1)
    dispersions: Optional[DispersionSpec] = F(None, "Variation between flights, the same for every controller; blank varies everything over the spread that is usual for this vehicle")
    flights: int = F(200, "Flights per controller", ge=1, le=100000)
    initial_tilt_deg: float = F(3.0, "Largest initial tilt", unit="deg", ge=0)
    max_tilt_deg: float = F(45.0, "Angle between the nose and where it should point beyond which a rocket is not held any more", unit="deg", gt=0)
    seed: int = F(0, "Random seed")


class TuneSpec(Spec):
    """Search controller gains against dispersed flights."""

    name: str = F("tuning", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather", default_factory=EnvironmentSpec)
    launch: LaunchSpec = F(doc="Rail or pad", default_factory=lambda: LaunchSpec(mode="pad"))
    controller: ControllerSpec = F(doc="Starting point; its type fixes what is tuned", default_factory=PidSpec)
    estimator: EstimatorSpec = F(doc="Navigation filter", default_factory=lambda: EstimatorSpec(type="mahony"))
    guidance: GuidanceSpec = F(doc="Attitude reference", default_factory=GuidanceSpec)
    bounds: dict[str, tuple[float, float]] = F(doc="Controller field to search range; empty tunes its main gains", default_factory=dict)
    method: Literal["cma", "gradient"] = F("cma", "Evolution strategy, or gradients through the simulator (PID only)")
    robustness: float = F(0.5, "0 minimises the average cost, 1 the worst flights", ge=0, le=1)
    dispersions: Optional[DispersionSpec] = F(None, "Variation between flights; blank varies everything over the spread that is usual for this vehicle")
    flights: int = F(64, "Flights per candidate", ge=1)
    iterations: int = F(30, "Search iterations", ge=1)
    seed: int = F(0, "Random seed")


class CalibrationSpec(Spec):
    """Fit episode parameters so that the simulation reproduces a recorded flight."""

    name: str = F("calibration", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather of the flight", default_factory=EnvironmentSpec)
    launch: LaunchSpec = F(doc="Rail or pad", default_factory=LaunchSpec)
    log: str = F(..., "Flight log: CSV, or a ground-station recording")
    columns: dict[str, str] = F(doc="Channel name to log column, for CSV files; 'time' is required", default_factory=dict)
    scales: dict[str, float] = F(doc="Multiplier to SI per channel (feet: 0.3048)", default_factory=dict)
    time_offset: Optional[float] = F(None, "Log time of liftoff; blank finds it", unit="s")
    window: tuple[float, float] = F((0.0, 1e9), "Seconds after liftoff to fit", unit="s")
    parameters: list[str] = F(["thrust_scale", "ca_scale"], "Episode parameters to estimate", min_length=1)
    prior_strength: float = F(1.0, "Weight of staying near nominal, in units of each parameter's usual spread", ge=0)
    iterations: int = F(60, "Optimiser iterations", ge=1)


class DesignVariable(Spec):
    path: str = F(..., "Where it lives in the vehicle, for example stages.0.parts.2.span")
    low: float = F(..., "Lower bound, SI")
    high: float = F(..., "Upper bound, SI")


class DesignConstraint(Spec):
    metric: Literal["min_stability", "max_stability", "rail_exit_speed", "max_mach", "max_acceleration", "landing_speed", "thrust_to_weight", "mass", "length",
                    "apogee", "wind_limit", "max_tilt", "nozzle_use"] = F(..., "Quantity; optimize/design.py says what each one is")
    low: Optional[float] = F(None, "Smallest allowed value")
    high: Optional[float] = F(None, "Largest allowed value")


class OptimizationSpec(Spec):
    """Change dimensions within bounds to reach a goal."""

    name: str = F("design study", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather", default_factory=EnvironmentSpec)
    launch: LaunchSpec = F(doc="Rail or pad", default_factory=LaunchSpec)
    variables: list[DesignVariable] = F(..., "What may change", min_length=1)
    objective: Literal["maximize_apogee", "target_apogee", "minimize_mass", "minimize_drift", "maximize_wind"] = F(
        "maximize_apogee", "Goal; 'maximize_wind' is the strongest wind in which the rocket still flies upright")
    target: Optional[float] = F(None, "Apogee for 'target_apogee'", unit="m", display=METRES)
    constraints: list[DesignConstraint] = F(doc="Limits every design must respect", default_factory=list)
    population: int = F(16, "Designs per iteration", ge=4)
    iterations: int = F(25, "Search iterations", ge=1)
    seed: int = F(0, "Random seed")
