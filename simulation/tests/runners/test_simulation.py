"""Integration test: a short end-to-end batched rollout via EpisodeRunner."""

import torch
import pytest

from vehicle.state import S
from policy.pid import PID
from runners.episode_runner import EpisodeRunner
from runners.history import SimulationHistory
from utils.math import quat_identity, euler_to_quat

BATCH = 3


def _initial_state(batch=BATCH):
    X0 = torch.zeros(batch, S.DIM)
    X0[..., S.ORI] = euler_to_quat(torch.tensor([0.05, 0.05, 0.0]))
    return X0


def _run(vehicle, burn=0.05, dt=0.01, policy_dt=0.01, batch=BATCH):
    runner = EpisodeRunner(motor_burn_duration=burn, dt=dt, policy_dt=policy_dt)
    setpoint = quat_identity().expand(batch, 4)
    return runner.run(
        initial_state=_initial_state(batch),
        setpoint=setpoint,
        policy=PID(dt=policy_dt),
        vehicle=vehicle,
    )


def test_run_returns_history(vehicle):
    assert isinstance(_run(vehicle), SimulationHistory)

def test_run_produces_states(vehicle):
    assert len(_run(vehicle).states) > 0

def test_episode_result_shapes(vehicle):
    ep = _run(vehicle).to_episode_result()
    T = ep.states.shape[0]
    assert ep.states.shape == (T, BATCH, S.DIM)
    assert ep.commands.shape == (T, BATCH, 2)
    assert ep.done.shape == (T, BATCH, 1)

def test_trajectory_is_finite(vehicle):
    ep = _run(vehicle).to_episode_result()
    assert torch.isfinite(ep.states).all()

def test_rocket_climbs(vehicle):
    ep = _run(vehicle, burn=0.2).to_episode_result()
    z0 = ep.states[0, :, 2]
    z_end = ep.states[-1, :, 2]
    assert torch.all(z_end > z0)

def test_mass_decreases_over_flight(vehicle):
    mass = _run(vehicle).get_extra_history("total_mass")  # (T, B, 1)
    assert (mass[-1] <= mass[0]).all()

def test_batched_dynamics_does_not_raise_aoa_ambiguity(vehicle):
    # Regression: the AoA warning used `speed > 5` (a (B,1) tensor) in a bool
    # context, which raised for batch > 1. A multi-sample rollout must run clean.
    _run(vehicle, batch=4)


def test_policy_dt_must_be_multiple_of_dt():
    with pytest.raises(ValueError):
        EpisodeRunner(motor_burn_duration=0.1, dt=0.003, policy_dt=0.01)
