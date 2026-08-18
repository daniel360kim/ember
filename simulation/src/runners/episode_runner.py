import torch
from tqdm import tqdm

from policy.base_policy import Policy
from runners.history import SimulationHistory
from runners.rocket_env import RocketEnv
from vehicle.base_vehicle import BaseVehicle
from vehicle.domain_randomization import EpisodePerturbation


class EpisodeRunner:
    def __init__(self, motor_burn_duration: float, dt: float, policy_dt: float):
        self.motor_burn_duration = motor_burn_duration
        self.dt = dt

        if policy_dt < dt:
            raise ValueError(f"policy_dt ({policy_dt}) must be >= sim dt ({dt})")
        ratio = policy_dt / dt
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(f"policy_dt ({policy_dt}) must be an integer multiple of dt ({dt})")
        self.steps_per_policy = round(ratio)

    def run(
        self,
        initial_state: torch.Tensor,
        setpoint: torch.Tensor,
        policy: Policy,
        vehicle: BaseVehicle,
        perturbation: EpisodePerturbation | None = None,
    ) -> SimulationHistory:
        """Run one batched rollout until all envs are done; return step history.

        If ``perturbation`` is provided and the vehicle supports it, plant
        parameters are randomized for this episode and cleared afterward.
        """
        apply_dr = perturbation is not None and hasattr(vehicle, "set_perturbation")
        if apply_dr:
            vehicle.set_perturbation(perturbation)

        try:
            env = RocketEnv(vehicle, self.dt, self.motor_burn_duration, setpoint)
            env.reset(initial_state)

            batch_dim = initial_state.shape[0]
            policy.reset()
            action = torch.zeros(batch_dim, 2)
            history = SimulationHistory()

            total_steps = int(round(self.motor_burn_duration / self.dt)) + 1
            steps_taken = 0
            with tqdm(total=total_steps, desc="Simulating", unit="step") as pbar:
                while not torch.all(env.done):
                    if steps_taken % self.steps_per_policy == 0:
                        action = policy.forward(env.X, setpoint)

                    result = env.step(action)
                    history.add(state=result.obs, command=action, done=env.done.clone())
                    steps_taken += 1
                    pbar.update(1)

            return history
        finally:
            if apply_dr and hasattr(vehicle, "clear_perturbation"):
                vehicle.clear_perturbation()
