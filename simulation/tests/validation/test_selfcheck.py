"""``ember verify`` passes here, and would not on an installation that computes something else."""

import math

import numpy as np
import pytest

from ember_sim import cli
from ember_sim.core.types import AirState
from ember_sim.sim.result import Flight
from ember_sim.validation import selfcheck
from ember_sim.validation.selfcheck import Check


def test_a_comparison():
    close = Check("height", 200.0, 200.001, "m", "a ruler", allowed=1e-4)
    assert close.passed and close.difference == pytest.approx(5e-6) and close.digits == 5
    assert not Check("height", 200.0, 201.0, "m", "a ruler", allowed=1e-4).passed
    assert not Check("height", 200.0, math.nan, "m", "a ruler", allowed=1e-4).passed
    assert Check("height", 200.0, 200.0, "m", "a ruler", allowed=0.0).digits == 15


def test_flights_with_known_answers_and_the_air():
    checks = [*selfcheck._without_air(), *selfcheck._with_air(), *selfcheck._standard_atmosphere()]
    assert len(checks) == 7 and all(c.passed for c in checks), checks


def test_a_little_less_gravity_is_noticed(monkeypatch):
    right = selfcheck._SameEverywhere.sample

    def light(self, t, pos_w, ep):
        air = right(self, t, pos_w, ep)
        return AirState(air.density, air.pressure, air.temperature, air.sound_speed, air.viscosity, air.wind_w, 0.999 * air.gravity_w)

    monkeypatch.setattr(selfcheck._SameEverywhere, "sample", light)
    assert not any(c.passed for c in selfcheck._without_air())


def test_the_flight_among_others_is_the_one_that_flies_alone(monkeypatch):
    """With a formula in place of the flights, which the next test makes."""
    batches = []

    def fly(mission, ep):
        batches.append(ep.data.numpy())
        return [Flight(np.zeros(1), {}, [], {"apogee": 100.0 + float(row.sum())}) for row in ep.data]

    monkeypatch.setattr(selfcheck, "_fly_mission", fly)
    check, = selfcheck._batch()
    many, one = batches
    assert check.passed and len(np.unique(many, axis=0)) == len(many) == 6 and (one == many[5]).all()


@pytest.mark.slow
def test_slopes_native_code_and_batches():
    checks = [*selfcheck._gradient(), *selfcheck._native_code(), *selfcheck._batch()]
    assert len(checks) == 5 and all(c.passed for c in checks), checks


@pytest.mark.parametrize("found, code, last", [(1.0, 0, "All 1 agree."), (1.1, 1, "1 of 1 differ. This installation does not compute what it should.")])
def test_the_command_says_so(monkeypatch, capsys, found, code, last):
    monkeypatch.setattr(selfcheck, "run_checks", lambda: iter([Check("speed", 1.0, found, "m/s", "a watch", allowed=1e-6)]))
    assert cli.main(["verify"]) == code
    assert capsys.readouterr().out.splitlines()[-1] == last
