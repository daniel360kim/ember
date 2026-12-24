"""Numerical settings and physics switches."""

from __future__ import annotations

from typing import Literal, Optional

from .base import METRES, F, Spec


class PhysicsOptions(Spec):
    """Individual effects can be switched off to see what they are worth."""

    aerodynamics: bool = F(True, "All aerodynamic forces")
    altitude_thrust: bool = F(True, "Correct thrust for ambient pressure")
    jet_damping: bool = F(True, "Rate damping from exhaust flow and changing inertia")
    mass_flow_forces: bool = F(True, "Small translational terms from the moving CG and internal mass flow")
    gimbal_inertia: bool = F(True, "Reaction of the airframe to the swinging motor; the CG moves with the motor either way")
    power_on_base_drag: bool = F(True, "Reduce base drag while the motor burns")


class SimulationSpec(Spec):
    integrator: Literal["dopri5", "rk4"] = F("dopri5", "Adaptive 5(4) with event location, or fixed-step RK4")
    rtol: float = F(1e-5, "Relative tolerance; 1e-5 places an apogee of 460 m within 2 cm, and one of 3.6 km within half a metre", gt=0, group="Integrator")
    atol: float = F(1e-6, "Absolute tolerance scale", gt=0, group="Integrator")
    dt: float = F(0.005, "Step for rk4, initial step for dopri5", unit="s", gt=0, group="Integrator")
    dt_max: float = F(0.1, "Largest step", unit="s", gt=0, group="Integrator")
    t_max: float = F(600.0, "Give up after this long", unit="s", gt=0)
    stop: Literal["landing", "apogee", "burnout", "time"] = F("landing", "Event that ends the simulation")
    output_rate: float = F(50.0, "Samples per second in the result", unit="Hz", gt=0)
    dtype: Literal["float64", "float32"] = F("float64", "Precision", advanced=True)
    device: Optional[str] = F(None, "torch device; blank chooses cpu for single flights", advanced=True)
    ground_height: float = F(0.0, "Landing height relative to the pad", unit="m", display=METRES, advanced=True)
    physics: PhysicsOptions = F(doc="Physics switches", default_factory=PhysicsOptions)
