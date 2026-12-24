"""Random numbers that belong to a flight and not to the batch it flies in."""

import numpy as np

from ember_sim.sensors import noise as noise_module
from ember_sim.sensors.noise import FlightNoise


def test_the_numbers_follow_from_seed_flight_and_tick():
    batch, ticks = FlightNoise(5, range(20), 3), np.array([0, 255, 256, 1000])
    alone = FlightNoise(5, [17], 3).at(np.zeros(4, int), ticks)
    np.testing.assert_array_equal(batch.at(np.full(4, 17), ticks), alone)
    np.testing.assert_array_equal(np.concatenate([batch.at(np.array([17]), ticks[i:i + 1]) for i in (3, 1, 0, 2)]), alone[[3, 1, 0, 2]])
    np.testing.assert_array_equal(batch.coming(17, 254)[1], alone[1])
    np.testing.assert_array_equal(batch.coming(17, 256)[0], alone[2])
    for other in (FlightNoise(6, [17], 3), FlightNoise(5, [16], 3)):
        assert (other.at(np.zeros(4, int), ticks) != alone).all()
    assert np.isfinite(FlightNoise(-1, [0], 2).at(np.zeros(1, int), np.zeros(1, int))).all(), "any seed will do"


def test_the_numbers_are_normal_and_independent():
    noise = FlightNoise(0, range(40), 4)
    blocks = [[noise.coming(row, tick) for row in range(40)] for tick in range(0, 1024, noise_module._TICKS)]
    numbers = np.concatenate(blocks, axis=1)        # flights, ticks, draws
    n = numbers.size
    assert abs(numbers.mean()) < 4 / np.sqrt(n) and abs(numbers.var() - 1.0) < 4 * np.sqrt(2 / n)
    for axis in range(3):       # neighbours along each axis have nothing to do with each other
        a, b = np.moveaxis(numbers, axis, 0)[:-1], np.moveaxis(numbers, axis, 0)[1:]
        assert abs((a * b).mean()) < 4 / np.sqrt(a.size)


def test_a_long_flight_does_not_fill_the_memory():
    noise = FlightNoise(0, [0], 2)
    start = noise.at(np.zeros(1, int), np.zeros(1, int))
    for tick in range(0, 20 * noise_module._TICKS, noise_module._TICKS):
        noise.at(np.zeros(1, int), np.array([tick]))
    assert len(noise._blocks) == noise_module._KEPT
    np.testing.assert_array_equal(noise.at(np.zeros(1, int), np.zeros(1, int)), start)
