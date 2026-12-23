from dataclasses import dataclass, field

import torch

from vehicle.base_vehicle import BaseVehicle
from vehicle.integrators import rk4_step
from vehicle.state import State, S
from utils.math import quat_rotate


@dataclass
class StepResult:
    """One batched env transition.

    ``obs`` is the pre-integration ``State`` at the current sim time (matches
    what ``SimulationHistory`` records). ``X`` is the post-integration raw
    state vector for policies / diffsim on the next tick.
    """

    obs: State
    X: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    info: dict = field(default_factory=dict)


class RocketEnv:
    """Batched rocket physics env. Owns integration and termination only — no policy."""

    def __init__(
        self,
        vehicle: BaseVehicle,
        dt: float,
        motor_burn_duration: float,
        setpoint: torch.Tensor,
        max_tilt_rad: float = torch.pi / 3,  # 60 deg
    ):
        self.vehicle = vehicle
        self.dt = dt
        self.motor_burn_duration = motor_burn_duration
        self.setpoint = setpoint
        self.max_tilt_rad = max_tilt_rad

        self.X: torch.Tensor | None = None
        self.t: torch.Tensor | None = None
        self.terminated: torch.Tensor | None = None
        self.truncated: torch.Tensor | None = None

    @property
    def done(self) -> torch.Tensor:
        return self.terminated | self.truncated

    def reset(self, initial_state: torch.Tensor) -> State:
        """Reset batched envs. ``initial_state`` shape: (B, S.DIM)."""
        batch_dim = initial_state.shape[0]
        self.X = initial_state.clone()
        self.t = torch.zeros((batch_dim, 1), dtype=torch.float32)
        self.terminated = torch.zeros((batch_dim, 1), dtype=torch.bool)
        self.truncated = torch.zeros((batch_dim, 1), dtype=torch.bool)
        return self.vehicle.get_state(self.X, self.t)

    def step(self, action: torch.Tensor) -> StepResult:
        """Integrate one step with ``action`` (B, U.DIM)."""
        self._check_termination()

        obs = self.vehicle.get_state(self.X, self.t)
        terminated = self.terminated.clone()
        truncated = self.truncated.clone()

        self.X = rk4_step(
            self.vehicle.dynamics,
            self.X,
            action,
            self.t,
            self.dt,
            project=self.vehicle.project,
        )
        self.t = self.t + self.dt

        batch_dim = self.X.shape[0]
        reward = torch.zeros((batch_dim, 1), dtype=torch.float32)

        return StepResult(
            obs=obs,
            X=self.X,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={},
        )

    def _check_termination(self) -> None:
        """Update termination flags from the current pre-step time."""
        self.truncated = self.t >= self.motor_burn_duration
        
        # Altitude termination
        position_z = self.X[..., 2:3] # (B,1)
        self.terminated = (position_z < 0) | (self.terminated)

        # Orientation termination: body +z axis tipped past max_tilt_rad from world up
        orientation_quat = self.X[..., S.ORI]
        up = torch.tensor([0., 0., 1.]).expand(*orientation_quat.shape[:-1], 3)
        b_hat = quat_rotate(orientation_quat, up)
        zenith = torch.arccos(b_hat[..., 2:3].clamp(-1.0, 1.0))  # (B,1)
        self.terminated = (zenith > self.max_tilt_rad) | self.terminated
