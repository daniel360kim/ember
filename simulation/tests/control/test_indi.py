"""Incremental inversion: what it knows, what it measures, and what that buys."""

import math

import numpy as np
import pytest
import scipy.signal
import torch
from control.flying import DT, F64, Team, atlas, atlas_spec, fly, loop_of, nominal

from ember_sim.control.base import NavState
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.control.indi import IndiController
from ember_sim.control.linearize import burn_model
from ember_sim.control.pid import PidController
from ember_sim.core.math3d import body_axis_w, quat_exp
from ember_sim.core.state import S
from ember_sim.sim.loop import ActuatorChain
from ember_sim.spec import LaunchSpec
from ember_sim.spec.control import IndiSpec, PidSpec


@pytest.fixture(scope="module")
def vehicle():
    return atlas()


def test_all_signals_pass_the_same_butterworth_filter(vehicle):
    controller = IndiController.from_spec(IndiSpec(filter_hz=15.0), vehicle, dt=DT)
    signal = np.random.default_rng(0).normal(size=(60, 1))
    state, out = torch.zeros(1, 8, dtype=F64), []
    for s in torch.as_tensor(signal).expand(60, 4):
        y, state = controller._filter(s[None], state)
        out.append(y[0].numpy())
    expected = scipy.signal.lfilter(*scipy.signal.butter(2, 15.0, fs=1 / DT), signal, axis=0)
    np.testing.assert_allclose(out, expected.repeat(4, axis=1), atol=1e-12)


def test_effectiveness_is_that_of_the_plant_but_never_vanishes(vehicle):
    controller, model = IndiController.from_spec(IndiSpec(), vehicle, dt=DT), burn_model(vehicle, 40)
    at = lambda t: controller.effectiveness(torch.tensor([[t]], dtype=F64))[0].numpy()  # noqa: E731
    np.testing.assert_allclose(at(model.time[17]), model.authority()[17])
    assert controller.effectiveness.y.min() >= 0.25 * model.authority().mean() - 1e-9


def test_without_a_disturbance_only_the_wanted_acceleration_is_left():
    """A rocket that nothing but the nozzle turns, as strongly as the controller believes. If the measured
    acceleration and the deflection are equally late, they cancel at every tick however hard the nozzle works,
    and what remains is a plain inversion. Any lag between the two would pass for a disturbance."""
    v = atlas(spec=atlas_spec(backlash_deg=0.0))
    spec = IndiSpec(attitude_bandwidth=4.0, rate_bandwidth=12.0)      # a lot of work for the nozzle
    controller, servo, ep = IndiController.from_spec(spec, v, dt=DT), v.plant.servo, nominal(1)
    chain = ActuatorChain(v.gimbal, dt=DT, compute_delay=v.spec.avionics.compute_delay)
    memory, line = controller.initial_memory(1, dtype=F64), chain.initial_memory(1, dtype=F64)
    time, zero = torch.full((1, 1), 2.0, dtype=F64), torch.zeros(1, 3, dtype=F64)
    g, h = controller.effectiveness(time)[0, 0].item(), DT / 20
    tilt, rate, nozzle, swing = 0.05, 0.3, torch.zeros(1, 2, dtype=F64), torch.zeros(1, 2, dtype=F64)
    plain, sent = [], []
    for _ in range(60):
        about_x = lambda angle: torch.tensor([[angle, 0.0, 0.0]], dtype=F64)  # noqa: E731
        nav = NavState(time, quat_exp(about_x(tilt)), about_x(rate), zero, zero[:, :1], zero, zero)
        command, memory = controller(nav, HoldVertical()(nav, nav.quat), memory)
        plain.append(spec.rate_bandwidth * (-spec.attitude_bandwidth * tilt - rate) / g)
        sent.append(command[0, 1].item())
        u, line = chain(command, ep, line)
        for _ in range(20):
            swing = swing + h * servo.rates(nozzle, swing, u, ep)[1]
            nozzle = nozzle + h * swing
            rate += h * g * nozzle[0, 1].item()
            tilt += h * rate
    assert np.ptp(plain) > 0.05 and abs(tilt) < 0.01
    np.testing.assert_allclose(sent, plain, atol=0.02 * np.ptp(plain))


def test_a_crooked_motor_is_flown_out_without_any_integral():
    """Half a degree of thrust misalignment leaves a proportional controller tilted for good. Felt as angular
    acceleration, it is gone in a moment. Without free play in the linkage, on which both would hunt."""
    v = atlas(launch=LaunchSpec(mode="pad"), spec=atlas_spec(backlash_deg=0.0))
    both = Team([IndiController.from_spec(IndiSpec(), v, dt=DT), PidController.from_spec(PidSpec(ki=0.0), v, dt=DT)], each=1)
    states = fly(v, loop_of(v, both), nominal(2, thrust_misalign=[math.radians(0.5), 0.0]), 1.2)
    lean = torch.rad2deg(body_axis_w(states[-50:, :, S.QUAT]))[..., :2].mean(0).norm(dim=-1)
    assert lean[1] > 0.5 and lean[0] < 0.1 * lean[1]


def test_filter_has_to_fit_the_control_rate(vehicle):
    with pytest.raises(ValueError, match="half the control rate, 50 Hz"):
        IndiController.from_spec(IndiSpec(filter_hz=60.0), vehicle, dt=DT)
