"""A training run as data: task, randomisation, policy, algorithm, budget."""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import Field

from .base import METRES, F, Spec
from .control import ControllerSpec, EstimatorSpec, GuidanceSpec, LqrSpec
from .environment import EnvironmentSpec
from .mission import DispersionSpec
from .vehicle import VehicleSpec


class CostWeights(Spec):
    """Per-second running cost. Smooth, so gradient methods and RL share one definition; RL reward is ``alive - cost``."""

    tilt: float = F(10.0, "Squared attitude error, rad^2", ge=0)
    rate: float = F(0.2, "Squared pitch and yaw rate, (rad/s)^2", ge=0)
    roll_rate: float = F(0.0, "Squared roll rate, (rad/s)^2", ge=0)
    gimbal: float = F(0.02, "Squared command over its limit", ge=0)
    gimbal_rate: float = F(0.02, "Squared slew rate of the command over the servo's rate limit", ge=0)
    drift: float = F(0.0, "Squared horizontal distance from the reference, m^2", ge=0)
    drift_velocity: float = F(0.0, "Squared horizontal speed, (m/s)^2", ge=0)
    alive: float = F(1.0, "Reward per second still flying (RL only)", ge=0)
    failure: float = F(5.0, "One-off cost of losing the vehicle", ge=0)
    terminal: float = F(1.0, "Multiplier on the final-state cost", ge=0)


class AscentTask(Spec):
    """Hold the guidance attitude from ignition through burnout."""

    type: Literal["ascent"] = "ascent"
    initial_tilt_deg: float = F(5.0, "Largest initial tilt", unit="deg", ge=0)
    initial_rate_deg_s: float = F(10.0, "Largest initial body rate", unit="deg/s", ge=0)
    start: Literal["pad", "flight", "mixed"] = F("mixed", "Start at ignition, at a random time in the burn, or both")
    max_tilt_deg: float = F(45.0, "Angle between the nose and where it should point that ends the episode as a failure", unit="deg", gt=0)
    guidance: GuidanceSpec = F(doc="Attitude reference", default_factory=GuidanceSpec)
    weights: CostWeights = F(doc="Cost weights", default_factory=CostWeights)


class LandingTask(Spec):
    """Descend tail-first and touch down softly on a landing motor lit at the right height."""

    type: Literal["landing"] = "landing"
    altitude: tuple[float, float] = F((20.0, 40.0), "Starting height range", unit="m", display=METRES)
    descent_speed: tuple[float, float] = F((5.0, 15.0), "Starting descent speed range", unit="m/s")
    lateral_offset: float = F(3.0, "Largest starting horizontal offset", unit="m", display=METRES, ge=0)
    initial_tilt_deg: float = F(5.0, "Largest initial tilt", unit="deg", ge=0)
    ignition_authority: float = F(0.0, "Share of the estimated ignition height by which a third action may shift it; 0 leaves the ignition to the estimate", ge=0, le=0.5)
    touchdown_speed: float = F(2.0, "Vertical speed that counts as a landing", unit="m/s", gt=0)
    touchdown_tilt_deg: float = F(10.0, "Tilt that counts as a landing", unit="deg", gt=0)
    max_tilt_deg: float = F(60.0, "Tilt that ends the episode as a failure", unit="deg", gt=0)
    weights: CostWeights = F(doc="Cost weights", default_factory=lambda: CostWeights(drift=0.02, drift_velocity=0.05, terminal=5.0))


TaskSpec = Annotated[Union[AscentTask, LandingTask], Field(discriminator="type")]

Feature = Literal[
    "attitude_error", "body_rate", "attitude_integral", "previous_action", "time", "burn_fraction",
    "altitude", "vertical_speed", "velocity", "position", "specific_force", "reference_rate",
    "mount_rotation", "mount_attitude_error", "mount_body_rate", "mount_attitude_integral",
]


class PolicyNetSpec(Spec):
    type: Literal["mlp", "gru", "linear"] = F("mlp", "Network family; all three export to the flight computer")
    hidden: list[int] = F([64, 64], "Hidden layer sizes")
    activation: Literal["tanh", "relu", "elu"] = F("tanh", "Nonlinearity")
    observations: list[Feature] = F(["attitude_error", "body_rate", "attitude_integral", "previous_action"], "What the policy sees; keep to signals the flight computer has")
    history: int = F(1, "Stacked past observations", ge=1, le=64)
    action: Literal["gimbal", "gimbal_rate", "torque", "residual", "mount"] = F("gimbal", "Nozzle angle, its rate, body torque as in v1, a correction to a classical controller, or the turning speed and tilt of a polar mount")
    residual_base: Optional[ControllerSpec] = F(None, "Controller corrected by 'residual', and if given by 'mount'")
    residual_scale: float = F(0.3, "Authority of the correction, fraction of the gimbal limit", gt=0, le=1)


class BpttSpec(Spec):
    """Backpropagation through the simulator (analytic policy gradient), v1's method."""

    type: Literal["bptt"] = "bptt"
    learning_rate: float = F(1e-2, "Adam step size", gt=0)
    horizon: Optional[int] = F(32, "Truncate gradients after this many control steps; blank uses the whole episode", ge=1)
    grad_clip: float = F(1.0, "Gradient norm clip", gt=0)


class ShacSpec(Spec):
    """Short-horizon actor-critic: analytic gradients over a short window plus a learned value."""

    type: Literal["shac"] = "shac"
    actor_lr: float = F(1e-2, "Actor step size", gt=0)
    critic_lr: float = F(5e-3, "Critic step size", gt=0)
    horizon: int = F(32, "Window length in control steps", ge=2)
    gamma: float = F(0.99, "Discount", gt=0, le=1)
    lam: float = F(0.95, "TD-lambda", ge=0, le=1)
    critic_iterations: int = F(4, "Critic passes per window", ge=1)
    target_smoothing: float = F(0.4, "Target-critic smoothing", ge=0, lt=1)
    grad_clip: float = F(1.0, "Gradient norm clip", gt=0)


class PpoSpec(Spec):
    """Proximal policy optimisation; treats the simulator as a black box."""

    type: Literal["ppo"] = "ppo"
    learning_rate: float = F(1e-3, "Adam step size", gt=0)
    horizon: int = F(32, "Control steps per environment per iteration", ge=2)
    epochs: int = F(5, "Passes over each batch", ge=1)
    minibatches: int = F(4, "Minibatches per pass", ge=1)
    gamma: float = F(0.99, "Discount", gt=0, le=1)
    lam: float = F(0.95, "GAE lambda", ge=0, le=1)
    clip: float = F(0.2, "Ratio clip", gt=0)
    entropy: float = F(0.0, "Entropy bonus", ge=0)
    value_coef: float = F(0.5, "Value-loss weight", ge=0)
    grad_clip: float = F(1.0, "Gradient norm clip", gt=0)
    target_kl: Optional[float] = F(0.02, "Adapts the step size to keep the policy change near this", gt=0)
    initial_std: float = F(0.5, "Initial exploration, fraction of the action range", gt=0)


class SacSpec(Spec):
    """Soft actor-critic: off-policy, sample efficient."""

    type: Literal["sac"] = "sac"
    learning_rate: float = F(1e-3, "Adam step size", gt=0)
    buffer: int = F(500_000, "Replay buffer transitions", ge=1000)
    batch: int = F(512, "Batch size", ge=16)
    gamma: float = F(0.99, "Discount", gt=0, le=1)
    tau: float = F(0.02, "Target smoothing", gt=0, le=1)
    updates_per_step: int = F(4, "Gradient steps per vectorised environment step", ge=1)
    warmup: int = F(5000, "Random transitions before learning", ge=0)
    target_entropy: Optional[float] = F(None, "Blank uses minus the action count")


class EsSpec(Spec):
    """Evolution strategy: no gradients at all. CMA-ES for gains and small policies, OpenAI-ES for larger ones."""

    type: Literal["es"] = "es"
    variant: Literal["cma", "openai"] = F("cma", "Covariance adaptation, or fixed isotropic noise with Adam")
    population: int = F(16, "Candidates per iteration", ge=4)
    sigma: float = F(0.3, "Initial search radius; 'openai' never changes it and does better with 0.1", gt=0)
    learning_rate: float = F(0.02, "Step size for 'openai'", gt=0)
    episodes: int = F(32, "Episodes per candidate", ge=1)


class ImitationSpec(Spec):
    """DAgger: the network flies, a model-based expert labels what it should have done."""

    type: Literal["imitation"] = "imitation"
    expert: ControllerSpec = F(doc="Controller to imitate", default_factory=LqrSpec)
    learning_rate: float = F(1e-3, "Adam step size", gt=0)
    epochs: int = F(4, "Passes over the data per iteration", ge=1)
    batch: int = F(2048, "Batch size", ge=16)
    buffer: int = F(300_000, "Aggregated samples kept", ge=1000)
    expert_fraction: float = F(0.5, "Initial fraction of steps flown by the expert, decays to zero", ge=0, le=1)


AlgorithmSpec = Annotated[Union[BpttSpec, ShacSpec, PpoSpec, SacSpec, EsSpec, ImitationSpec], Field(discriminator="type")]


class TrainingSpec(Spec):
    name: str = F("policy", "Name shown in the run list")
    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Nominal air; randomisation is applied on top", default_factory=EnvironmentSpec)
    task: TaskSpec = F(doc="What to learn", default_factory=AscentTask)
    randomization: Optional[DispersionSpec] = F(None, "Domain randomisation; blank varies everything over the spread that is usual for this vehicle")
    randomization_ramp: int = F(0, "Iterations over which randomisation grows from zero to full", ge=0)
    estimator: EstimatorSpec = F(doc="What the policy's inputs come from", default_factory=lambda: EstimatorSpec(type="noisy"))
    policy: PolicyNetSpec = F(doc="Network", default_factory=PolicyNetSpec)
    algorithm: AlgorithmSpec = F(doc="Learning algorithm", default_factory=BpttSpec)
    num_envs: int = F(256, "Rockets simulated in parallel", ge=1)
    sim_dt: float = F(0.01, "Physics step (RK4)", unit="s", gt=0)
    iterations: int = F(120, "Training iterations", ge=1)
    max_env_steps: Optional[int] = F(None, "Stop after this many environment steps", ge=1)
    max_minutes: Optional[float] = F(None, "Stop after this much wall time", unit="min", gt=0)
    eval_every: int = F(10, "Iterations between evaluations", ge=1)
    eval_episodes: int = F(128, "Episodes per evaluation", ge=1)
    snapshot_envs: int = F(64, "Rockets recorded per evaluation for the gym view", ge=0, le=1024)
    seed: int = F(0, "Random seed")
    device: Optional[str] = F(None, "torch device; blank picks cuda when present, else cpu")
    init_from: Optional[str] = F(None, "Checkpoint or run id to continue from")
