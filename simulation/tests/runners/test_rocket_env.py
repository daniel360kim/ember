"""Unit tests for RocketEnv reset/step lifecycle."""

import torch
import pytest

from vehicle.state import S
from runners.rocket_env import RocketEnv
from utils.math import quat_identity, euler_to_quat


def _initial_state(batch=2):
    X0 = torch.zeros(batch, S.DIM)
    X0[..., S.ORI] = euler_to_quat(torch.tensor([0.05, 0.05, 0.0]))
    return X0


def test_reset_returns_state(vehicle):
    env = RocketEnv(vehicle, dt=0.01, motor_burn_duration=0.1, setpoint=quat_identity().expand(2, 4))
    obs = env.reset(_initial_state())
    assert obs.position.shape == (2, 3)
    assert env.X.shape == (2, S.DIM)
    assert not env.done.any()


def test_step_advances_time(vehicle):
    env = RocketEnv(vehicle, dt=0.01, motor_burn_duration=0.1, setpoint=quat_identity().expand(2, 4))
    env.reset(_initial_state())
    t0 = env.t.clone()
    result = env.step(torch.zeros(2, 2))
    assert torch.all(env.t == t0 + 0.01)
    assert result.X.shape == (2, S.DIM)
    assert result.reward.shape == (2, 1)


def test_truncates_after_burn_duration(vehicle):
    burn = 0.05
    dt = 0.01
    env = RocketEnv(vehicle, dt=dt, motor_burn_duration=burn, setpoint=quat_identity().expand(1, 4))
    env.reset(_initial_state(batch=1))
    action = torch.zeros(1, 2)
    while not torch.all(env.done):
        env.step(action)
    assert env.t[0, 0].item() >= burn


def test_step_result_obs_matches_pre_step_state(vehicle):
    env = RocketEnv(vehicle, dt=0.01, motor_burn_duration=0.2, setpoint=quat_identity().expand(1, 4))
    env.reset(_initial_state(batch=1))
    X_before = env.X.clone()
    t_before = env.t.clone()
    result = env.step(torch.zeros(1, 2))
    expected_obs = vehicle.get_state(X_before, t_before)
    assert torch.allclose(result.obs.to_tensor(), expected_obs.to_tensor())
    assert torch.all(result.X == env.X)


def test_zero_reward_placeholder(vehicle):
    env = RocketEnv(vehicle, dt=0.01, motor_burn_duration=0.05, setpoint=quat_identity().expand(1, 4))
    env.reset(_initial_state(batch=1))
    result = env.step(torch.zeros(1, 2))
    assert torch.all(result.reward == 0)
