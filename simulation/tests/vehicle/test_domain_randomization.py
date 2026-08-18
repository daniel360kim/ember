"""Domain randomization unit tests."""

from pathlib import Path

import torch

from vehicle.domain_randomization import (
    DomainRandomizationConfig,
    DomainRandomizer,
    EpisodePerturbation,
)
from runners.episode_runner import EpisodeRunner
from policy.pid import PID
from vehicle.state import S
from utils.math import euler_to_quat, quat_identity

DR_PATH = str(
    Path(__file__).resolve().parents[2] / "configs" / "domain_randomization" / "default.yaml"
)


def test_identity_is_ones_and_zeros():
    p = EpisodePerturbation.identity(4)
    assert p.thrust_scale.shape == (4, 1)
    assert torch.allclose(p.thrust_scale, torch.ones(4, 1))
    assert torch.allclose(p.wind_world, torch.zeros(4, 3))
    assert torch.allclose(p.gimbal_misalign_rad, torch.zeros(4, 2))


def test_disabled_config_samples_identity():
    rng = DomainRandomizer(DomainRandomizationConfig.disabled())
    p = rng.sample(3)
    ident = EpisodePerturbation.identity(3)
    assert torch.allclose(p.thrust_scale, ident.thrust_scale)
    assert torch.allclose(p.wind_world, ident.wind_world)


def test_enabled_config_from_yaml_samples_in_range():
    cfg = DomainRandomizationConfig.from_yaml(DR_PATH)
    assert cfg.enabled
    g = torch.Generator().manual_seed(0)
    rng = DomainRandomizer(cfg, generator=g)
    p = rng.sample(32)

    lo, hi = cfg.thrust_scale
    assert torch.all(p.thrust_scale >= lo - 1e-6)
    assert torch.all(p.thrust_scale <= hi + 1e-6)

    speed_xy = torch.linalg.norm(p.wind_world[:, :2], dim=-1)
    wlo, whi = cfg.wind_horizontal_speed_mps
    assert torch.all(speed_xy >= wlo - 1e-5)
    assert torch.all(speed_xy <= whi + 1e-5)

    assert torch.all(torch.abs(p.gimbal_misalign_rad) <= torch.deg2rad(torch.tensor(cfg.gimbal_misalign_deg)) + 1e-6)


def test_identity_perturbation_matches_nominal_thrust(vehicle):
    t = torch.tensor([[1.0]])
    nominal = vehicle.gimbal.motor.get_thrust(t).clone()
    vehicle.set_perturbation(EpisodePerturbation.identity(1))
    assert torch.allclose(vehicle.gimbal.motor.get_thrust(t), nominal)
    vehicle.clear_perturbation()
    assert torch.allclose(vehicle.gimbal.motor.get_thrust(t), nominal)


def test_thrust_scale_scales_force(vehicle):
    t = torch.tensor([[1.0]])
    nominal = vehicle.gimbal.motor.get_thrust(t).clone()
    p = EpisodePerturbation.identity(1)
    p.thrust_scale = torch.tensor([[1.5]])
    vehicle.set_perturbation(p)
    assert torch.allclose(vehicle.gimbal.motor.get_thrust(t), nominal * 1.5)
    vehicle.clear_perturbation()


def test_episode_runner_applies_and_clears_perturbation(vehicle):
    runner = EpisodeRunner(motor_burn_duration=0.05, dt=0.01, policy_dt=0.01)
    X0 = torch.zeros(1, S.DIM)
    X0[..., S.ORI] = euler_to_quat(torch.tensor([0.05, 0.05, 0.0]))
    p = EpisodePerturbation.identity(1)
    p.thrust_scale = torch.tensor([[1.25]])
    p.wind_world = torch.tensor([[2.0, 0.0, 0.0]])

    runner.run(
        initial_state=X0,
        setpoint=quat_identity().expand(1, 4),
        policy=PID(dt=0.01),
        vehicle=vehicle,
        perturbation=p,
    )
    # Cleared after episode
    assert torch.allclose(vehicle.gimbal.motor.thrust_scale, torch.ones(1, 1))
    assert torch.allclose(vehicle.aero.wind_world, torch.zeros(1, 3))


def test_wind_changes_aero_relative_velocity(vehicle):
    X = torch.zeros(1, S.DIM)
    X[..., S.ORI] = euler_to_quat(torch.tensor([0.0, 0.0, 0.0]))
    X[..., S.VEL] = torch.tensor([[0.0, 0.0, 50.0]])
    t = torch.zeros(1, 1)

    w0 = vehicle.aero.get_wrench(X, t)
    p = EpisodePerturbation.identity(1)
    p.wind_world = torch.tensor([[10.0, 0.0, 0.0]])
    vehicle.set_perturbation(p)
    w1 = vehicle.aero.get_wrench(X, t)
    vehicle.clear_perturbation()

    # With crosswind, aero force should differ from still air
    assert not torch.allclose(w0.force_world, w1.force_world)
