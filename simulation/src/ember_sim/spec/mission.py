"""One flight or a Monte Carlo batch: everything needed to reproduce it, in one file."""

from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import field_validator

from ..core.param_defs import PARAM_INDEX
from .base import F, Spec
from .control import ControllerSpec, EstimatorSpec, GuidanceSpec, NoController
from .environment import EnvironmentSpec, LaunchSpec
from .simulation import SimulationSpec
from .vehicle import VehicleSpec


class Dispersion(Spec):
    """Distribution of one episode parameter. For normal, low and high are mean -/+ 2 sigma."""

    distribution: Literal["uniform", "normal", "fixed"] = "uniform"
    low: Union[float, list[float]] = F(..., "Lower bound, one value or one per component")
    high: Optional[Union[float, list[float]]] = F(None, "Upper bound; ignored for 'fixed'")
    nominal: Optional[Union[float, list[float]]] = F(None, "Value in the nominal flight, ignored for 'fixed'; blank leaves that as the vehicle and the weather say")

    @property
    def numbers(self) -> list[float]:
        """All that it names."""
        return [v for given in (self.low, self.high, self.nominal) if given is not None for v in (given if isinstance(given, list) else [given])]


class DispersionSpec(Spec):
    """What varies between flights. Keys are the names in ``core.param_defs.PARAMS``."""

    enabled: bool = True
    parameters: dict[str, Dispersion] = F(doc="Episode parameter name to distribution", default_factory=dict)

    @field_validator("parameters")
    @classmethod
    def _known(cls, v: dict[str, Dispersion]) -> dict[str, Dispersion]:
        for name, d in v.items():
            if name not in PARAM_INDEX:
                raise ValueError(f"unknown episode parameter {name!r}; known: {', '.join(PARAM_INDEX)}")
            p = PARAM_INDEX[name]
            if p.largest is not None and max(d.numbers) > p.largest:
                raise ValueError(f"{name} can be {p.largest:g} {p.unit} at most, because the simulator has no room for more")
        return v

    @property
    def corrections(self) -> "DispersionSpec":
        """What sets the nominal flight apart from what the vehicle and the weather say: values that hold for every flight, and those around which others vary."""
        values = {name: d.low if d.distribution == "fixed" else d.nominal for name, d in self.parameters.items() if self.enabled}
        return DispersionSpec(parameters={name: Dispersion(distribution="fixed", low=value) for name, value in values.items() if value is not None})


class MissionSpec(Spec):
    name: str = F("flight", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather", default_factory=EnvironmentSpec)
    launch: LaunchSpec = F(doc="Rail or pad", default_factory=LaunchSpec)
    controller: ControllerSpec = F(doc="Flight controller", default_factory=NoController)
    estimator: EstimatorSpec = F(doc="Navigation filter", default_factory=EstimatorSpec)
    guidance: GuidanceSpec = F(doc="Attitude reference", default_factory=GuidanceSpec)
    simulation: SimulationSpec = F(doc="Numerics", default_factory=SimulationSpec)
    flights: int = F(1, "Number of flights; the first is always nominal", ge=1, le=100000)
    dispersions: Optional[DispersionSpec] = F(None, "Variation between flights; blank varies everything over the spread that is usual for this vehicle")
    seed: int = F(0, "Random seed")
