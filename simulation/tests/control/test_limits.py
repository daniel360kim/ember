"""What limits a loop, against closed forms, against the margins, and against loops that were changed accordingly."""

import math

import numpy as np
import pytest
import torch
from control.flying import DT, atlas, atlas_spec, loop_of

from ember_sim.control.analysis import linearize_loop, surroundings
from ember_sim.control.base import ZeroController
from ember_sim.control.limits import burn_facts, growth, phase_budget, stable_gains
from ember_sim.control.linearize import nozzle_delay
from ember_sim.control.lqr import LqrController
from ember_sim.control.pid import PidController
from ember_sim.spec.control import LqrSpec, PidSpec

CRUISE = 2.0        # s, between the thrust peak and burnout


@pytest.fixture(scope="module")
def smooth():
    """The Atlas without free play, the one thing in its loop that has no slope."""
    return atlas(spec=atlas_spec(backlash_deg=0.0))


@pytest.fixture(scope="module")
def around(smooth):
    return surroundings(smooth, loop_of(smooth, ZeroController()), np.array([CRUISE]))


def pid(vehicle, scale: float = 1.0, **gains) -> PidController:
    spec = PidSpec(**{"kp": 0.5, "ki": 0.1, "kd": 0.1, **gains})
    return PidController.from_spec(spec.model_copy(update={name: scale * getattr(spec, name) for name in ("kp", "ki", "kd")}), vehicle, dt=DT)


def trip_of(around, controller):
    return around.closed_by(controller).round_trip(0)


def test_the_range_of_stable_gains_ends_at_the_margins(smooth, around):
    for controller in (pid(smooth), LqrController.from_spec(LqrSpec(), smooth, dt=DT)):
        trip = trip_of(around, controller)
        found = trip.scalars()
        assert found["stable"]
        assert stable_gains(trip) == pytest.approx((10 ** (-found["gain_reduction_db"] / 20), 10 ** (found["gain_margin_db"] / 20)), rel=2e-3)


def test_gains_that_are_too_strong_are_told_by_how_much(smooth, around):
    trip = trip_of(around, pid(smooth, 6.0))
    low, high = stable_gains(trip)
    assert not trip.scalars()["stable"] and high < 1.0
    for factor, stable in ((0.99 * low, False), (1.01 * low, True), (0.99 * high, True), (1.01 * high, False)):
        assert trip_of(around, pid(smooth, 6.0 * factor)).scalars()["stable"] is stable


def test_gains_that_are_too_weak_are_told_by_how_much(smooth, around):
    trip = trip_of(around, pid(smooth, 0.05))
    low, high = stable_gains(trip)
    assert not trip.scalars()["stable"] and low > 1.0
    assert high == 16.0                                         # nobody looks beyond
    for factor, stable in ((0.99 * low, False), (1.01 * low, True), (high, True)):
        assert trip_of(around, pid(smooth, 0.05 * factor)).scalars()["stable"] is stable


def test_nothing_makes_up_for_a_controller_that_does_not_steer(around):
    assert all(math.isnan(end) for end in stable_gains(trip_of(around, ZeroController())))


def test_the_phase_budget_adds_up_to_the_margin(smooth, around):
    model = around.closed_by(pid(smooth))
    budget = phase_budget(model, 0, smooth.gimbal, nozzle_delay(smooth))
    found = model.round_trip(0).scalars()
    parts = [budget[name] for name in ("controller", "servo", "delay", "sampling", "airframe")]
    assert sum(parts) == pytest.approx(budget["margin"]) and budget["margin"] == pytest.approx(found["phase_margin_deg"], abs=0.05)
    assert budget["controller"] > 0 > max(budget["servo"], budget["delay"], budget["sampling"])


def test_taking_the_delay_away_gives_back_what_it_took(smooth):
    quicker = atlas(spec=atlas_spec(backlash_deg=0.0, command_delay=0.0))
    before, after = (
        phase_budget(linearize_loop(v, loop_of(v, pid(v)), [CRUISE]), 0, v.gimbal, nozzle_delay(v)) for v in (smooth, quicker))
    won = after["delay"] - before["delay"]
    assert won == pytest.approx(math.degrees(0.01 * before["frequency"]), rel=1e-3)         # of a transport delay of 10 ms
    assert after["margin"] - before["margin"] == pytest.approx(won, rel=0.02)
    assert [after[name] for name in ("controller", "servo", "sampling")] == pytest.approx([before[name] for name in ("controller", "servo", "sampling")], rel=0.02)


def test_there_is_no_budget_without_a_crossover(smooth, around):
    assert phase_budget(around.closed_by(ZeroController()), 0, smooth.gimbal, nozzle_delay(smooth)) is None


def test_the_air_sets_the_smallest_gain(smooth, around):
    """Without an integral, a tilt is held if the nozzle pushes harder than the air: Kp times authority against tipping."""
    facts = burn_facts(smooth, around)
    assert facts["time"] == pytest.approx([CRUISE]) and facts["thrust"][0] > 5.0 and facts["speed"][0] > 5.0 and facts["altitude"][0] > 5.0
    kp = 0.5
    least = 10 ** (-trip_of(around, pid(smooth, kp=kp, ki=0.0)).scalars()["gain_reduction_db"] / 20)
    assert facts["tipping"][0] > 0 and least == pytest.approx(facts["tipping"][0] / (facts["authority"][0] * kp), rel=0.02)


def test_growth_counts_unstable_times_only():
    time = np.linspace(0.0, 2.0, 2001)
    rate = np.where(time < 0.5, 4.0, -3.0)
    assert growth(time, rate) == pytest.approx(math.exp(2.0), rel=0.01)
    assert growth(time, np.full_like(time, -1.0)) == 1.0
    assert growth(time, np.where(time < 1.0, np.nan, 0.0)) == 1.0


def test_controllers_share_what_surrounds_them(smooth, around):
    """Cutting a loop open once gives the same as linearizing it with each controller."""
    for controller in (pid(smooth), LqrController.from_spec(LqrSpec(), smooth, dt=DT)):
        whole = linearize_loop(smooth, loop_of(smooth, controller), [CRUISE])
        shared = around.closed_by(controller)
        assert whole.states == shared.states
        with torch.no_grad():
            for name in "abcde":
                np.testing.assert_allclose(getattr(whole, name), getattr(shared, name), atol=1e-12)
