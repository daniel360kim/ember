import time
from dataclasses import dataclass
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from vehicle.config import VehicleConfig
from vehicle.atlas_v1 import build_vehicle
from vehicle.domain_randomization import DomainRandomizer, DomainRandomizationConfig
from policy.base_policy import Policy
from policy.mlp import MLP
from runners.episode_runner import EpisodeRunner
from runners.episode_result import EpisodeResult
from runners.history import SimulationHistory
from runners.run_logger import RunLogger
from vehicle.state import S

from utils.math import euler_to_quat, quat_identity, quat_mul, quat_inv, normalize_quat


@dataclass
class LossBreakdown:
    total: torch.Tensor
    att: torch.Tensor
    rate: torch.Tensor
    active_frac: float


class TrainRunner:
    def __init__(
        self,
        duration: float,
        dt: float,
        config_path: str,
        policy: Policy,
        policy_dt: float,
        domain_randomization_path: str | None = "configs/domain_randomization/default.yaml",
    ):
        self.duration = duration
        self.dt = dt
        self.policy_dt = policy_dt
        self.config_path = config_path
        self.domain_randomization_path = domain_randomization_path

        vehicle_config = VehicleConfig.from_yaml(config_path)
        self.vehicle = build_vehicle(vehicle_config)

        if domain_randomization_path is not None and Path(domain_randomization_path).is_file():
            self.domain_randomizer = DomainRandomizer.from_yaml(domain_randomization_path)
        else:
            self.domain_randomizer = DomainRandomizer(DomainRandomizationConfig.disabled())

        self.policy = policy

    def run(self, *, n_epochs: int = 100, lr: float = 0.005, tag: str = "train"):
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        plot_epochs = {0, n_epochs // 2, n_epochs - 1}
        debug_snapshots: list[tuple[int, np.ndarray, np.ndarray]] = []

        episode_runner = EpisodeRunner(
            motor_burn_duration=self.duration,
            dt=self.dt,
            policy_dt=self.policy_dt,
        )

        BATCH_DIM = 100
        start_euler_deg = [3.0, 5.0, 0.0]
        start_orientation = euler_to_quat(
            torch.tensor([np.deg2rad(v) for v in start_euler_deg])
        )
        setpoint = quat_identity().expand(BATCH_DIM, 4)

        logger = RunLogger(
            config=self._build_config(
                n_epochs=n_epochs,
                lr=lr,
                batch_dim=BATCH_DIM,
                start_euler_deg=start_euler_deg,
            ),
            tag=tag,
            vehicle_config_path=self.config_path,
        )
        if self.domain_randomization_path is not None:
            dr_src = Path(self.domain_randomization_path)
            if dr_src.is_file():
                import shutil

                shutil.copy2(dr_src, logger.run_dir / "domain_randomization.yaml")

        for i in range(n_epochs):
            t0 = time.perf_counter()
            initial_state = torch.zeros(BATCH_DIM, S.DIM)
            initial_state[..., S.ORI] = start_orientation

            perturbation = self.domain_randomizer.sample(BATCH_DIM)
            history = episode_runner.run(
                initial_state=initial_state,
                setpoint=setpoint,
                policy=self.policy,
                vehicle=self.vehicle,
                perturbation=perturbation,
            )

            losses = self.calculate_loss(history.to_episode_result(), setpoint=setpoint)
            traj = self._trajectory_metrics(history)

            optimizer.zero_grad()
            losses.total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), float("inf"))
            optimizer.step()

            epoch_metrics = {
                "epoch": i + 1,
                "loss": float(losses.total.detach()),
                "loss_att": float(losses.att.detach()),
                "loss_rate": float(losses.rate.detach()),
                "active_frac": losses.active_frac,
                "grad_norm": float(grad_norm),
                "epoch_time_s": time.perf_counter() - t0,
                **traj,
                **perturbation.to_log_dict(0),
            }
            logger.log_epoch(epoch_metrics)

            if logger.best_epoch == i + 1:
                logger.save_checkpoint(
                    "best.pt",
                    {
                        "epoch": i + 1,
                        "policy_state_dict": self.policy.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": epoch_metrics["loss"],
                    },
                )

            if i in plot_epochs:
                debug_snapshots.append(self._snapshot_history(history, epoch=i))

        logger.save_checkpoint(
            "final.pt",
            {
                "epoch": n_epochs,
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
        )

        if debug_snapshots:
            fig = self._plot_debug_histories(debug_snapshots, total_epochs=n_epochs)
            logger.save_figure(fig, "training_rollouts.png")
            plt.close(fig)

        logger.finish(
            {
                "n_epochs": n_epochs,
                "final_loss": epoch_metrics["loss"],
                "final_max_tilt_deg": epoch_metrics.get("max_tilt_deg"),
                "domain_randomization": self.domain_randomizer.config.to_dict(),
            }
        )
        return logger.run_dir

    def _build_config(
        self,
        *,
        n_epochs: int,
        lr: float,
        batch_dim: int,
        start_euler_deg: list[float],
    ) -> dict:
        policy_cfg: dict = {"type": type(self.policy).__name__}
        if isinstance(self.policy, MLP):
            policy_cfg.update(
                {
                    "hidden_dim": self.policy.network[0].out_features,
                    "max_output": self.policy.max_output,
                    "state_dim": self.policy.network[0].in_features,
                    "action_dim": self.policy.network[-1].out_features,
                }
            )

        return {
            "mode": "train",
            "sim": {
                "duration": self.duration,
                "dt": self.dt,
                "policy_dt": self.policy_dt,
                "vehicle_config": self.config_path,
            },
            "train": {
                "n_epochs": n_epochs,
                "lr": lr,
                "optimizer": "Adam",
                "batch_dim": batch_dim,
                "start_euler_deg": start_euler_deg,
                "setpoint": "identity",
            },
            "policy": policy_cfg,
            "domain_randomization": self.domain_randomizer.config.to_dict(),
            "domain_randomization_path": self.domain_randomization_path,
        }

    def _trajectory_metrics(self, history: SimulationHistory, batch_idx: int = 0) -> dict:
        tilt = history.get_tilt_history()[:, batch_idx, 0]
        ang_vel = history.get_angular_velocity_history()[:, batch_idx, :2]
        gimbal = history.get_gimbal_angle_history()[:, batch_idx]
        return {
            "max_tilt_deg": float(np.max(np.abs(tilt))),
            "final_tilt_deg": float(np.abs(tilt[-1])),
            "rms_ang_vel_xy_deg": float(np.sqrt(np.mean(ang_vel**2))),
            "max_gimbal_deg": float(np.max(np.abs(gimbal))),
        }

    def _snapshot_history(
        self, history: SimulationHistory, epoch: int, batch_idx: int = 0
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Copy plot arrays to numpy so snapshots don't retain the autograd graph."""
        orientations = history.get_orientation_euler_history()[:, batch_idx].copy()
        gimbal_angles = history.get_gimbal_angle_history()[:, batch_idx].copy()
        return epoch, orientations, gimbal_angles

    def _plot_debug_histories(
        self, snapshots: list[tuple[int, np.ndarray, np.ndarray]], total_epochs: int
    ):
        """Orientation and gimbal angle for each snapshot epoch."""
        n = len(snapshots)
        fig, ax = plt.subplots(nrows=n, ncols=2, figsize=(10, 3 * n))
        if n == 1:
            ax = ax[np.newaxis, :]
        fig.suptitle("Training rollouts (first / mid / last epoch)")

        duration = self.duration
        for row, (epoch, orientations, gimbal_angles) in enumerate(snapshots):
            t = np.linspace(0, duration, len(orientations))
            row_label = f"Epoch {epoch + 1}/{total_epochs}"

            ax[row, 0].plot(t, orientations[:, 0], label="X")
            ax[row, 0].plot(t, orientations[:, 1], label="Y")
            ax[row, 0].plot(t, orientations[:, 2], label="Z")
            ax[row, 0].legend()
            ax[row, 0].set_title(f"{row_label} — Orientation")
            ax[row, 0].set_xlabel("Time (s)")
            ax[row, 0].set_ylabel("Orientation (deg)")

            ax[row, 1].plot(t, gimbal_angles[:, 0], label="X")
            ax[row, 1].plot(t, gimbal_angles[:, 1], label="Y")
            ax[row, 1].legend()
            ax[row, 1].set_title(f"{row_label} — Gimbal Angle")
            ax[row, 1].set_xlabel("Time (s)")
            ax[row, 1].set_ylabel("Angle (deg)")

        fig.tight_layout()
        return fig

    def calculate_loss(self, episode_result: EpisodeResult, setpoint: torch.Tensor) -> LossBreakdown:
        """Attitude + rate loss on body-frame x/y axes (matches PID error definition)."""
        states = episode_result.states  # (T, B, S.DIM)
        done = episode_result.done  # (T, B, 1)

        q = normalize_quat(states[..., S.ORI])
        q_sp = normalize_quat(setpoint.expand(*q.shape[:-1], 4))
        q_error = quat_mul(quat_inv(q), q_sp)
        q_error = q_error * torch.where(q_error[..., 3:4] < 0, -1.0, 1.0)
        att_error = q_error[..., :2]

        ang_vel_xy = states[..., S.ANG_VEL][..., :2]

        mask_att = (~done).expand_as(att_error).to(att_error.dtype)
        mask_ang_vel = (~done).expand_as(ang_vel_xy).to(ang_vel_xy.dtype)

        n = mask_att.sum().clamp_min(1)
        loss_att = (att_error.square() * mask_att).sum() / n
        loss_rate = (ang_vel_xy.square() * mask_ang_vel).sum() / n
        active_frac = float((~done).to(torch.float32).mean().detach())

        total_loss = 10 * loss_att + 1 * loss_rate
        return LossBreakdown(
            total=total_loss,
            att=loss_att,
            rate=loss_rate,
            active_frac=active_frac,
        )


if __name__ == "__main__":
    duration = 3.4
    # MLP.forward feeds it quat-error-xy (2) + angular velocity (3) = 5 inputs.
    policy = MLP(5, 2, 64, 0.5)
    runner = TrainRunner(
        duration,
        dt=0.01,
        config_path="configs/vehicles/atlas.yaml",
        policy=policy,
        policy_dt=0.01,
    )
    runner.run()
