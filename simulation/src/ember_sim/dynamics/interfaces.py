"""What the plant needs from the models around it.

Shapes: ``B`` batch, ``K`` motors, ``M`` recovery devices. Time ``t`` is (B, 1) seconds
since launch command and may differ per row, so vectorized environments can reset rows
independently and the adaptive integrator can step rows at their own pace.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor, nn

from ..core.params import EpisodeParams
from ..core.types import AirState, Loads, MassState, PropulsionState

if TYPE_CHECKING:
    from ..core.state import StateLayout
    from .plant import ControlLayout

NEVER = 1.0e9  # "has not happened": large, finite, and safe in arithmetic


@dataclass
class EpisodeContext:
    """Discrete, per-row facts the continuous dynamics depend on. Changed only by events."""

    ep: EpisodeParams
    t_ignite: Tensor        # (B, K) time each motor was lit, NEVER if not yet
    on_rail: Tensor         # (B, 1) 1 while guided by the rail or held on the pad, else 0
    t_deploy: Tensor        # (B, M) time each recovery device opened, NEVER if not yet
    fill_time: Tensor       # (B, M) s, inflation time fixed at deployment

    def replace(self, **kw) -> "EpisodeContext":
        return replace(self, **kw)

    def where(self, mask: Tensor, other: "EpisodeContext") -> "EpisodeContext":
        m = mask.reshape(-1, 1)
        return EpisodeContext(
            ep=self.ep.where(m, other.ep),
            t_ignite=torch.where(m, other.t_ignite, self.t_ignite),
            on_rail=torch.where(m, other.on_rail, self.on_rail),
            t_deploy=torch.where(m, other.t_deploy, self.t_deploy),
            fill_time=torch.where(m, other.fill_time, self.fill_time),
        )


class EnvironmentModel(Protocol):
    earth_rate_w: Tensor  # (3,) Earth rotation in ENU, zeros when disabled

    def sample(self, t: Tensor, pos_w: Tensor, ep: EpisodeParams) -> AirState: ...


class PropulsionModel(Protocol):
    """K motors. Static tensors are (K, ...) in the body frame at zero deflection."""

    count: int
    aft_b: Tensor           # (K, 3) motor aft end (nozzle exit)
    axis_b: Tensor          # (K, 3) unit thrust direction
    exit_radius: Tensor     # (K,)
    case_mass: Tensor       # (K,) inert mass
    case_cg: Tensor         # (K,) m along the motor axis from the aft end
    case_inertia: Tensor    # (K, 2) transverse, axial, about its own CG
    gimbaled: Tensor        # (K,) 1 if it swings with the TVC mount, else 0
    burn_time: Tensor       # (K,) s, nominal

    def sample(self, t: Tensor, t_ignite: Tensor, pressure: Tensor, ep: EpisodeParams) -> PropulsionState: ...


class AeroModel(Protocol):
    ref_area: float
    ref_length: float

    def loads(
        self,
        air: AirState,
        v_air_b: Tensor,        # (B, 3) velocity of the vehicle relative to the air, at the CG, body axes
        omega_b: Tensor,        # (B, 3)
        cg_b: Tensor,           # (B, 3)
        ep: EpisodeParams,
        *,
        exhaust_area: Tensor,   # (B, 1) m^2 of base currently filled by burning nozzles
        fin_deflection: Tensor | None = None,  # (B, n_control_fins) rad
        airbrake: Tensor | None = None,        # (B, 1) deployment, 0 to 1
    ) -> Loads: ...


@dataclass
class Kinematics:
    """Quantities the plant has already worked out, shared with plug-in modules."""

    t: Tensor
    x: Tensor
    u: Tensor
    rot: Tensor             # (B, 3, 3) body -> world
    omega_b: Tensor
    v_air_b: Tensor         # (B, 3)
    air: AirState
    mass: MassState
    propulsion: PropulsionState
    thrust: Loads


@dataclass
class ModuleOutput:
    loads: Loads | None = None
    xdot: dict[str, Tensor] = field(default_factory=dict)   # derivative of each state block it owns
    h_rel: Tensor | None = None                             # (B, 3) angular momentum relative to the body
    h_rel_dot: Tensor | None = None                         # (B, 3) its body-frame rate
    aux: dict[str, Tensor] = field(default_factory=dict)


class PlantModule(nn.Module):
    """Optional subsystem: recovery, bending mode, reaction wheel, control fins, airbrakes.

    Only the plant knows how the blocks of all its modules are laid out in the state and
    control vectors, so it tells each module once, through :meth:`bind`.
    """

    #: extra state blocks this module integrates, name -> size
    states: dict[str, int] = {}
    #: extra control channels it reads from ``u``, name -> size
    controls: dict[str, int] = {}

    _layout: StateLayout | None = None
    _control_layout: ControlLayout | None = None

    def bind(self, layout: StateLayout, controls: ControlLayout) -> None:
        self._layout, self._control_layout = layout, controls

    def _state(self, k: Kinematics, name: str) -> Tensor:
        return k.x[:, self._layout[name]]

    def _command(self, k: Kinematics, name: str) -> Tensor:
        return k.u[:, self._control_layout[name]]

    def contribute(self, k: Kinematics, ctx: EpisodeContext) -> ModuleOutput:
        raise NotImplementedError
