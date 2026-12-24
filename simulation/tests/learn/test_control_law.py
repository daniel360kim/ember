"""The picture of what a controller does about a tilt."""

import math

import numpy as np
import pytest
from deploy.policies import atlas, policy_of, steady_hand

from ember_sim.control.factory import build_controller
from ember_sim.learn.control_law import control_law
from ember_sim.learn.policy import vehicle_facts
from ember_sim.spec import LqrSpec, PidSpec, PolicyNetSpec

DT = 0.01


def test_a_policy_and_a_pid_with_the_same_gains_have_the_same_picture():
    policy = steady_hand(0.8, 0.15)
    facts = policy.interface.facts
    law = control_law(policy, atlas(), facts, points=5)
    pid = control_law(build_controller(PidSpec(ki=0.0), atlas(), dt=DT), atlas(), facts, points=5)
    np.testing.assert_allclose(pid.gains, np.broadcast_to([0.8, 0.15], pid.gains.shape), rtol=1e-3)
    np.testing.assert_allclose(law.gains, pid.gains, rtol=0.1)      # squashing makes the policy a little softer
    np.testing.assert_allclose([law.centre, pid.centre], 0.0, atol=1e-9)
    assert law.command.shape == (5, 2, 5, 5) and abs(law.command[:, :, 2, 2]).max() < 1e-9
    # Leaning to one side and turning further that way both call for the nozzle to push back, up to its limit.
    assert (np.diff(law.command, axis=-1) > -1e-12).all() and (np.diff(law.command, axis=-2) > -1e-12).all()
    assert pid.command.max() == pytest.approx(facts.gimbal_limit) and pid.command.min() == pytest.approx(-facts.gimbal_limit)
    assert np.sign(law.command).tolist() == np.sign(np.round(pid.command, 12)).tolist()


def test_a_policy_that_is_off_centre_or_does_nothing_says_so():
    policy = steady_hand(0.8, 0.15)
    policy.actor.head.bias.data[0] = 0.2
    law = control_law(policy, atlas(), policy.interface.facts, points=3)
    # With the bias the nozzle is centred only while the rocket leans the other way.
    lean = 0.2 * policy.interface.facts.gimbal_limit / 0.8
    assert abs(law.centre[0]).max() == pytest.approx(lean, rel=0.1) and abs(law.centre[0]).min() < 1e-9
    for weights in policy.actor.parameters():
        weights.data.zero_()
    assert np.isnan(control_law(policy, atlas(), policy.interface.facts, points=3).centre).all()


def test_gains_that_follow_the_burn_show():
    facts = vehicle_facts(atlas(), dt=DT)
    scheduled = control_law(build_controller(LqrSpec(), atlas(), dt=DT), atlas(), facts, points=3)
    assert np.ptp(scheduled.gains[:, 0, 0]) > 0.05 and (scheduled.gains > 0).all()
    assert scheduled.time[0] > 0 and scheduled.time[-1] < facts.burn_time


@pytest.mark.parametrize("spec", [
    PolicyNetSpec(type="gru", hidden=[8], observations=["attitude_error", "body_rate", "previous_action"]),
    PolicyNetSpec(hidden=[8], history=3, action="torque", observations=["attitude_error", "altitude", "velocity", "burn_fraction"]),
    PolicyNetSpec(hidden=[8], action="residual", residual_base=PidSpec()),
])
def test_every_kind_of_policy_has_one(spec):
    policy = policy_of(spec)
    law = control_law(policy, atlas(), policy.interface.facts, points=3)
    assert np.isfinite(law.command).all() and np.isfinite(law.gains).all() and np.ptp(law.command) > math.radians(0.1)
