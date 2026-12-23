"""What a policy will cost, before there is code for it."""

import pytest
from deploy.policies import DT, exported, policy_of

from ember_sim.deploy.estimate import estimate_cost
from ember_sim.deploy.export import Cost
from ember_sim.spec import PolicyNetSpec


@pytest.mark.parametrize("kind", ["gru-rate", "relu-torque"])
def test_the_estimate_is_what_the_export_will_say(kind):
    policy, _, code = exported(kind)
    guess, truth = estimate_cost(policy), Cost.of(code, DT)
    # The code around the network has a few functions, tables and variables of its own.
    assert guess.operations == pytest.approx(truth.operations, rel=0.02) and guess.time == pytest.approx(truth.time, rel=0.02)
    assert 0 <= truth.flash - guess.flash <= 600 and 0 <= truth.ram - guess.ram <= 800


def test_it_grows_with_the_network():
    small, large = (estimate_cost(policy_of(PolicyNetSpec(hidden=hidden))) for hidden in ([16], [512, 512]))
    assert small.load < 0.01 < 0.1 < large.load and large.ram > 1_000_000
