"""The closed form for a control tick against stepping through every sample."""

import math

import numpy as np
import pytest

from ember_sim.sensors.lowpass import LowPass

CASES = [(8e-4, 10), (1.1e-4, 67), (0.05, 1), (0.05, 40), (8e-4, 1), (0.0, 5)]


@pytest.mark.parametrize("time_constant, samples", CASES)
def test_response_to_a_ramp(time_constant, samples, dt=0.01, fine=1000):
    lp = LowPass.over_tick(time_constant, dt, samples)
    u0, u1, y0 = 0.7, -1.3, 0.25
    keep = math.exp(-dt / samples / fine / time_constant) if time_constant else 0.0
    y, taken = y0, []
    for k in range(samples * fine):
        u = u0 + (u1 - u0) * (k + (0.5 if time_constant else 1.0)) / (samples * fine)
        y = keep * y + (1 - keep) * u
        if (k + 1) % fine == 0:
            taken.append(y)
    y1 = lp.decay * y0 + lp.old * u0 + lp.new * u1
    mean = 0.5 * (u0 + u1) + lp.lead * (u1 - u0) - lp.lag * (y1 - y0)
    assert y1 == pytest.approx(taken[-1], abs=2e-5)
    assert mean == pytest.approx(np.mean(taken), abs=2e-5)


@pytest.mark.parametrize("time_constant, samples", CASES)
def test_noise_of_the_last_sample_and_of_the_mean(time_constant, samples, dt=0.01):
    """Covariance, for a filter that starts at zero and noise with an RMS of 1 once it has settled."""
    lp = LowPass.over_tick(time_constant, dt, samples)
    keep = math.exp(-dt / samples / time_constant) if time_constant else 0.0
    # Weight of the k-th kick in the last sample and in the mean of all samples.
    last = keep ** np.arange(samples)[::-1] * math.sqrt(1 - keep**2)
    mean = np.array([sum(keep**i for i in range(samples - k)) for k in range(samples)]) * math.sqrt(1 - keep**2) / samples
    kicks = np.stack([last, mean])
    model = np.array([[lp.latest, 0.0], [lp.shared - lp.lag * lp.latest, lp.rest]])
    np.testing.assert_allclose(model @ model.T, kicks @ kicks.T, atol=1e-12)
