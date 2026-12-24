"""Learning from an expert: what is remembered, who flies, and whether the student ends up doing the same."""

import math

import numpy as np
import pytest
import torch
from small_runs import NOMINAL, make_env, training

from ember_sim.core.state import S
from ember_sim.learn.algorithms import imitation, make_algorithm
from ember_sim.learn.algorithms.imitation import Lessons
from ember_sim.learn.policy import ActorNet
from ember_sim.spec import AscentTask, DispersionSpec, ImitationSpec, LqrSpec, PidSpec, PolicyNetSpec

PD = PidSpec(kp=0.6, ki=0.0, kd=0.12)
FLYING = AscentTask(start="flight", initial_tilt_deg=3.0)


def student(policy: PolicyNetSpec, *, envs: int = 8, estimator: str = "truth", task: AscentTask = FLYING, randomization: DispersionSpec | None = None,
            iterations: int = 100, compile: bool = False, **algorithm):
    spec = training(task, envs=envs, estimator=estimator, policy=policy, randomization=randomization or DispersionSpec.typical())
    env = make_env(spec, compile=compile)
    torch.manual_seed(0)
    actor = ActorNet(policy, env.obs_dim, env.act_dim)
    spec = ImitationSpec(**{"expert": PD, "batch": 128, "buffer": 4096, **algorithm})
    return make_algorithm(spec, env, actor, iterations=iterations, generator=torch.Generator().manual_seed(1))


@pytest.fixture
def brief(monkeypatch):
    """Iterations of 24 instead of 64 control steps."""
    monkeypatch.setattr(imitation, "_STEPS", 24)


def test_the_last_lessons_are_kept():
    kept = Lessons(6, 1, 0, 1, 1)
    for k in range(4):
        obs = 10.0 * k + torch.arange(4.0).reshape(2, 2, 1)     # two steps of two rockets
        kept.add(obs, -obs, torch.zeros(2, 2, dtype=torch.bool), torch.zeros(2, 0))
        assert len(kept) == min(6, 4 * (k + 1))
    assert sorted(kept.obs[0, :, 0].tolist()) == [22.0, 23.0, 30.0, 31.0, 32.0, 33.0]
    assert torch.equal(kept.wanted, -kept.obs)


def test_a_linear_student_ends_up_with_the_gains_of_a_pd_controller():
    """From small motions of nominal rockets, for which the output of the network is still a straight line."""
    policy = PolicyNetSpec(type="linear", observations=["attitude_error", "body_rate"])
    task = AscentTask(start="flight", initial_tilt_deg=1.5, initial_rate_deg_s=10.0)
    learner = student(policy, envs=16, task=task, randomization=NOMINAL, learning_rate=0.03, epochs=25)
    for i in range(2):
        metrics = learner.iterate(i)
    limit, scale = math.radians(5.0), math.radians(10.0)
    p, d = PD.kp * scale / limit, PD.kd / limit
    # The error is the turn that would restore the reference. +dx turns about -y, +dy about +x. The controller
    # differentiates the tilt itself, half a tick late, which in the terms of the student is some more proportional gain.
    np.testing.assert_allclose(learner.actor.head.weight.detach(), [[0, -p, 0, d, 0], [p, 0, -d, 0, 0]], atol=0.25)
    assert metrics["loss"] < 1e-3 and learner.env_steps == 2 * 64 * 16
    assert metrics["expert_fraction"] == pytest.approx(0.5 * (1 - 1 / 50))


def test_the_expert_sees_the_truth_and_the_student_the_sensors():
    learner = student(PolicyNetSpec(hidden=[4]), estimator="mahony")
    learner.env.reset()
    for _ in range(3):
        learner.env.step(torch.zeros(8, 2))
    nav, ref = learner._truth()
    x, seen = learner.env.state.x, learner.env.state.nav
    assert torch.equal(nav.quat, x[:, S.QUAT]) and torch.equal(nav.velocity, x[:, S.VEL]) and torch.equal(nav.altitude, x[:, 2:3])
    assert not torch.allclose(seen.quat, nav.quat, atol=1e-4) and torch.equal(nav.time, seen.time)
    torch.testing.assert_close(ref.quat[:, :2], torch.zeros(8, 2))


def test_who_flies(brief):
    """With a share of one the lessons are exactly what was done, with a share of zero the student acts alone."""
    policy = PolicyNetSpec(hidden=[4], observations=["attitude_error", "previous_action"])
    for share in (1.0, 0.0):
        learner = student(policy)
        learner._gather(share)
        obs, wanted, over = (v[0, :192].unflatten(0, (24, 8)) for v in (learner.lessons.obs, learner.lessons.wanted, learner.lessons.over))
        same = ~over[:-1]
        done, own = obs[1:, :, 2:], learner.actor(obs, obs.new_zeros(24, 8, 0))[0][:-1]
        torch.testing.assert_close(done[same], (wanted[:-1] if share else own)[same])
        assert (wanted[:-1] - own)[same].abs().max() > 0.05


def test_a_recurrent_student_learns_from_stretches_with_the_memory_it_had(brief):
    """Going through a remembered stretch again gives the very actions that were flown, across the ends of episodes."""
    policy = PolicyNetSpec(type="gru", hidden=[6], observations=["attitude_error", "body_rate", "previous_action"])
    learner = student(policy, task=AscentTask(start="flight", initial_tilt_deg=9.0, initial_rate_deg_s=60.0, max_tilt_deg=10.0), buffer=1000)
    with torch.no_grad():
        learner.actor.head.weight.mul_(100.0)
        for _ in range(2):
            learner._gather(0.0)
    lessons = learner.lessons
    assert (lessons.length, lessons.strands, len(lessons)) == (24, 41, 16) and lessons.over[:, 8:16].any() and lessons.start[8:16].abs().max() > 0
    strands, memory = slice(8, 16), lessons.start[8:16]
    for k in range(23):
        action, memory = learner.actor(lessons.obs[k, strands], memory)
        on = ~lessons.over[k, strands]
        memory = memory * on[:, None]
        torch.testing.assert_close(lessons.obs[k + 1, strands, 5:][on], action[on])
    before = learner._study()
    for _ in range(8):
        after = learner._study()
    assert after < 0.8 * before


def test_a_saved_state_continues_the_same_way(brief, tmp_path):
    learner = student(PolicyNetSpec(hidden=[4]), epochs=1)
    learner.iterate(0)
    torch.save(learner.state_dict(), tmp_path / "state.pt")
    twin = student(PolicyNetSpec(hidden=[4]), epochs=1)
    twin.actor.load_state_dict(learner.actor.state_dict())
    twin.load_state_dict(torch.load(tmp_path / "state.pt", weights_only=True))
    twin.lessons = learner.lessons
    for one in (learner, twin):
        one.generator.manual_seed(3)
        one._study()
    assert all(torch.equal(a, b) for a, b in zip(learner.actor.parameters(), twin.actor.parameters()))


@pytest.mark.slow
def test_a_small_network_flies_almost_as_well_as_the_regulator_it_learned_from():
    policy = PolicyNetSpec(hidden=[32, 32], observations=["attitude_error", "body_rate", "previous_action", "burn_fraction"], history=3)
    learner = student(policy, envs=128, estimator="noisy", task=AscentTask(), expert=LqrSpec(), batch=1024, buffer=200_000, iterations=14, compile=True)
    before = learner.env.snapshot(learner.actor, 128, seed=1)[0]
    for i in range(14):
        learner.iterate(i)
    after = learner.env.snapshot(learner.actor, 128, seed=1)[0]
    assert before["success"] < 0.3 and after["success"] > 0.95 and after["cost"] < 0.1 * before["cost"], (before, after)
