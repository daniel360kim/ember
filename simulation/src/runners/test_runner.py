import torch
import numpy as np
import matplotlib.pyplot as plt

from vehicle.atlas_v1 import build_vehicle
from vehicle.config import VehicleConfig
from vehicle.state import S

from policy.base_policy import Policy
from policy.pid import PID
from runners.episode_runner import EpisodeRunner
from runners.history import SimulationHistory
from runners.run_logger import RunLogger

from utils.math import euler_to_quat, quat_identity

class TestRunner:
    def __init__(self, duration: float, dt: float, config_path: str, policy: Policy, policy_dt: float):
        self.duration = duration
        self.dt = dt
        self.policy_dt = policy_dt
        self.config_path = config_path

        vehicle_config = VehicleConfig.from_yaml(config_path)
        self.vehicle = build_vehicle(vehicle_config)

        self.policy = policy

    def run(self, *, tag: str = "test", log: bool = True) -> SimulationHistory:
        start_euler_deg = [3.0, 5.0, 0.0]
        start_orientation = euler_to_quat(
            torch.tensor([np.deg2rad(v) for v in start_euler_deg])
        )
        initial_state = torch.zeros(1, S.DIM)
        initial_state[..., S.ORI] = start_orientation
        setpoint = quat_identity().expand(1, 4)  # upright

        episode_runner = EpisodeRunner(
            motor_burn_duration=self.duration,
            dt=self.dt,
            policy_dt=self.policy_dt,
        )
        history = episode_runner.run(
            initial_state=initial_state,
            setpoint=setpoint,
            policy=self.policy,
            vehicle=self.vehicle,
        )

        if log:
            self._log_run(history, tag=tag, start_euler_deg=start_euler_deg)

        return history

    def _log_run(
        self,
        history: SimulationHistory,
        *,
        tag: str,
        start_euler_deg: list[float],
    ) -> None:
        logger = RunLogger(
            config={
                "mode": "test",
                "sim": {
                    "duration": self.duration,
                    "dt": self.dt,
                    "policy_dt": self.policy_dt,
                    "vehicle_config": self.config_path,
                },
                "policy": {"type": type(self.policy).__name__},
                "initial": {"start_euler_deg": start_euler_deg, "setpoint": "identity"},
            },
            tag=tag,
            vehicle_config_path=self.config_path,
        )

        positions = history.get_position_history()[:, 0]
        velocities = history.get_velocity_history()[:, 0]
        orientations = history.get_orientation_euler_history()[:, 0]
        angular_velocities = history.get_angular_velocity_history()[:, 0]
        gimbal_angles = history.get_gimbal_angle_history()[:, 0]
        tilt = history.get_tilt_history()[:, 0, 0]
        masses = history.get_extra_history(key="total_mass")[:, 0]
        thrusts = history.get_extra_history(key="thrust")[:, 0]
        cgs = history.get_extra_history(key="cg")[:, 0]
        mmois = np.diagonal(
            history.get_extra_history(key="mmoi")[:, 0], axis1=1, axis2=2
        )
        apogee = float(np.max(positions[:, 2]))

        logger.save_npz(
            "trajectory.npz",
            positions=positions,
            velocities=velocities,
            orientations=orientations,
            angular_velocities=angular_velocities,
            gimbal_angles=gimbal_angles,
            tilt=tilt,
            masses=masses,
            thrusts=thrusts,
            cgs=cgs,
            mmois=mmois,
        )

        fig = self._make_debug_figure(
            duration=self.duration,
            positions=positions,
            velocities=velocities,
            orientations=orientations,
            angular_velocities=angular_velocities,
            gimbal_angles=gimbal_angles,
            masses=masses,
            thrusts=thrusts,
            cgs=cgs,
            mmois=mmois,
        )
        logger.save_figure(fig, "trajectory.png")
        plt.close(fig)

        logger.finish(
            {
                "apogee_m": apogee,
                "max_tilt_deg": float(np.max(np.abs(tilt))),
                "final_tilt_deg": float(np.abs(tilt[-1])),
                "max_gimbal_deg": float(np.max(np.abs(gimbal_angles))),
            }
        )
        print(f"Rocket reached apogee of {apogee} m")

    @staticmethod
    def _make_debug_figure(
        *,
        duration: float,
        positions,
        velocities,
        orientations,
        angular_velocities,
        gimbal_angles,
        masses,
        thrusts,
        cgs,
        mmois,
    ):
        fig, ax = plt.subplots(nrows=5, ncols=2, figsize=(12, 14))

        ax[0, 0].plot(np.linspace(0, duration, len(positions[:, 0])), positions[:, 0], label="X")
        ax[0, 0].plot(np.linspace(0, duration, len(positions[:, 1])), positions[:, 1], label="Y")
        ax[0, 0].plot(np.linspace(0, duration, len(positions[:, 2])), positions[:, 2], label="Z")
        ax[0, 0].legend()
        ax[0, 0].set_title("Position")
        ax[0, 0].set_xlabel("Time (s)")
        ax[0, 0].set_ylabel("Position (m)")

        ax[1, 0].plot(np.linspace(0, duration, len(orientations[:, 0])), orientations[:, 0], label="X")
        ax[1, 0].plot(np.linspace(0, duration, len(orientations[:, 1])), orientations[:, 1], label="Y")
        ax[1, 0].plot(np.linspace(0, duration, len(orientations[:, 2])), orientations[:, 2], label="Z")
        ax[1, 0].legend()
        ax[1, 0].set_title("Orientation")
        ax[1, 0].set_xlabel("Time (s)")
        ax[1, 0].set_ylabel("Orientation (deg)")

        ax[1, 1].plot(np.linspace(0, duration, len(angular_velocities[:, 0])), angular_velocities[:, 0], label="X")
        ax[1, 1].plot(np.linspace(0, duration, len(angular_velocities[:, 1])), angular_velocities[:, 1], label="Y")
        ax[1, 1].plot(np.linspace(0, duration, len(angular_velocities[:, 2])), angular_velocities[:, 2], label="Z")
        ax[1, 1].legend()
        ax[1, 1].set_title("Ang. Velocity")
        ax[1, 1].set_xlabel("Time (s)")
        ax[1, 1].set_ylabel("Ang. Velocity (deg/s)")

        ax[0, 1].plot(np.linspace(0, duration, len(velocities[:, 0])), velocities[:, 0], label="X")
        ax[0, 1].plot(np.linspace(0, duration, len(velocities[:, 1])), velocities[:, 1], label="Y")
        ax[0, 1].plot(np.linspace(0, duration, len(velocities[:, 2])), velocities[:, 2], label="Z")
        ax[0, 1].set_title("Velocity")
        ax[0, 1].set_xlabel("Time (s)")
        ax[0, 1].set_ylabel("Velocity (m/s)")

        ax[2, 0].plot(np.linspace(0, duration, len(masses)), masses)
        ax[2, 0].set_title("Vehicle mass")
        ax[2, 0].set_xlabel("Time (s)")
        ax[2, 0].set_ylabel("Vehicle mass (kg)")

        ax[2, 1].plot(np.linspace(0, duration, len(thrusts)), thrusts)
        ax[2, 1].set_title("Motor thrust")
        ax[2, 1].set_xlabel("Time (s)")
        ax[2, 1].set_ylabel("Thrust (N)")

        ax[3, 0].plot(np.linspace(0, duration, len(gimbal_angles[:, 0])), gimbal_angles[:, 0], label="X")
        ax[3, 0].plot(np.linspace(0, duration, len(gimbal_angles[:, 1])), gimbal_angles[:, 1], label="Y")
        ax[3, 0].legend()
        ax[3, 0].set_title("Gimbal Angle")
        ax[3, 0].set_xlabel("Time (s)")
        ax[3, 0].set_ylabel("Angle (deg)")

        ax[4, 0].plot(np.linspace(0, duration, len(cgs[:, 2])), cgs[:, 2])
        ax[4, 0].set_title("Center of gravity (z)")
        ax[4, 0].set_xlabel("Time (s)")
        ax[4, 0].set_ylabel("Cg (z) (m)")

        t_mmoi = np.linspace(0, duration, len(mmois))
        ax[4, 1].plot(t_mmoi, mmois[:, 0], label="Ixx")
        ax[4, 1].plot(t_mmoi, mmois[:, 1], label="Iyy")
        ax[4, 1].plot(t_mmoi, mmois[:, 2], label="Izz")
        ax[4, 1].legend()
        ax[4, 1].set_title("MMOI (diagonal)")
        ax[4, 1].set_xlabel("Time (s)")
        ax[4, 1].set_ylabel("Inertia (kg·m²)")

        fig.tight_layout()
        return fig


if __name__ == "__main__":
    duration = 3.4
    policy = PID(dt=0.01)
    runner = TestRunner(
        duration,
        dt=0.001,
        config_path="configs/vehicles/atlas.yaml",
        policy=policy,
        policy_dt=0.01,
    )
    runner.run()


