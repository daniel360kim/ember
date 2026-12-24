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


class DispersionSpec(Spec):
    """What varies between flights. Keys are the names in ``core.param_defs.PARAMS``."""

    enabled: bool = True
    parameters: dict[str, Dispersion] = F(doc="Episode parameter name to distribution", default_factory=dict)

    @field_validator("parameters")
    @classmethod
    def _known(cls, v: dict[str, Dispersion]) -> dict[str, Dispersion]:
        for name in v:
            if name not in PARAM_INDEX:
                raise ValueError(f"unknown episode parameter {name!r}; known: {', '.join(PARAM_INDEX)}")
        return v

    @property
    def corrections(self) -> "DispersionSpec":
        """What holds for every flight, the nominal one included."""
        return DispersionSpec(parameters={name: d for name, d in self.parameters.items() if self.enabled and d.distribution == "fixed"})

    @classmethod
    def typical(cls, *groups: str) -> "DispersionSpec":
        """Uniform over the suggested spread of every parameter (optionally only some groups)."""
        return cls(parameters={
            p.name: Dispersion(low=p.spread[0], high=p.spread[1])
            for p in PARAM_INDEX.values() if p.spread and (not groups or p.group in groups)
        })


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
    dispersions: DispersionSpec = F(doc="Variation between flights", default_factory=lambda: DispersionSpec(enabled=False))
    seed: int = F(0, "Random seed")
