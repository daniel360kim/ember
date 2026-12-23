"""The flight computer's navigation against its own C++, compiled for this machine."""

import math

import numpy as np
import pytest
import torch
from estimation.firmware_navigation import COMPILER, FIRMWARE, FirmwareNavigation
from sensors.rigid_motion import RigidMotion

from ember_sim.core.math3d import quat_error, quat_exp, quat_from_euler, quat_mul, quat_rotate_inv, tilt_angle
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.estimation.mahony import MahonyEstimator, mahony_step
from ember_sim.estimation.pad import pressure_altitude
from ember_sim.sensors.avionics import AvionicsSensors, TickMeasurement
from ember_sim.spec.vehicle import Avionics, Imu

F64 = torch.float64
G = 9.80665
UP = torch.tensor([[0.0, 0.0, 1.0]], dtype=F64)

needs_firmware = pytest.mark.skipif(COMPILER is None or not FIRMWARE.is_dir(), reason="needs g++ and the firmware sources")


@pytest.fixture(scope="module")
def firmware(tmp_path_factory):
    return FirmwareNavigation(tmp_path_factory.mktemp("firmware"))


def measurement(gyro, accel, pressure=101325.0, new=0.0, dtype=F64):
    gyro, accel = (torch.as_tensor(v, dtype=dtype).reshape(1, 3) for v in (gyro, accel))
    p, n = (torch.tensor([[v]], dtype=dtype) for v in (pressure, new))
    return TickMeasurement(gyro, accel, p, n, gyro, accel, torch.full_like(p, 288.15))


def upright(**blocks):
    x = torch.zeros(1, 17, dtype=F64)
    x[:, 6] = 1.0
    for name, value in blocks.items():
        x[:, getattr(S, name)] = value
    return x


@needs_firmware
def test_filter_step_by_step(firmware):
    """Random rates, and specific forces of 0.7 to 1.3 g so that the gate opens and closes all the time."""
    rng, n = np.random.default_rng(0), 2000
    gyro = rng.normal(0, 1.5, (n, 3)).astype(np.float32)
    direction = rng.normal(size=(n, 3))
    size = G * rng.uniform(0.7, 1.3, (n, 1))
    accel = (direction / np.linalg.norm(direction, axis=1, keepdims=True) * size).astype(np.float32)
    assert 0.3 < np.mean((size > 0.9 * G) & (size < 1.1 * G)) < 0.4
    q0 = rng.normal(size=4)
    q0 /= np.linalg.norm(q0)
    theirs = firmware.attitude(q0, gyro, accel, 0.004)

    up = UP.float().expand(n, 3)
    before = torch.tensor(np.vstack([q0, theirs[:-1]]), dtype=torch.float32)
    one_step = mahony_step(before, torch.tensor(gyro), torch.tensor(accel), up, 0.004)
    np.testing.assert_allclose(one_step, theirs, atol=2.5e-7)     # two units in the last place

    q = torch.tensor(q0[None], dtype=F64)
    for g, a in zip(torch.tensor(gyro, dtype=F64).split(1), torch.tensor(accel, dtype=F64).split(1)):
        q = mahony_step(q, g, a, UP, 0.004)
    np.testing.assert_allclose(q[0], theirs[-1], atol=1e-5)


@needs_firmware
def test_the_pad_attitude_is_where_the_firmware_settles(firmware):
    """After 30 s on a tilted pad with a biased gyro: level by the accelerometer, less a tilt of bias / kp."""
    true = quat_exp(torch.tensor([[0.06, -0.09, 0.0]], dtype=F64))
    accel = G * quat_rotate_inv(true, UP) + torch.tensor([[0.15, 0.1, 0.0]], dtype=F64)
    up_b = accel / accel.norm()
    bias = torch.tensor([[0.03, -0.02, 0.01]], dtype=F64)
    bias = bias - (bias * up_b).sum() * up_b        # about the vertical it would turn the heading for ever
    n = 30000
    settled = firmware.attitude([0, 0, 0, 1.0], bias.expand(n, 3), accel.expand(n, 3), 1e-3)[-1]
    aligned = MahonyEstimator(dt=0.01).initial_memory(measurement(bias, accel), upright(QUAT=true))[:, :4]
    settled = torch.tensor(settled[None], dtype=F64)
    np.testing.assert_allclose(quat_rotate_inv(aligned, UP), quat_rotate_inv(settled, UP), atol=5e-5)
    assert float(quat_error(aligned, settled)[0, :3].norm()) < 1e-3, "the firmware finds the same heading, zero, when it boots level"
    level = MahonyEstimator(dt=0.01).initial_memory(measurement([0, 0, 0], accel), upright(QUAT=true))[:, :4]
    assert float(2 * quat_error(level, aligned)[0, :3].norm()) == pytest.approx(float(bias.norm()), rel=0.01)


@needs_firmware
def test_altitude_and_climb_rate(firmware):
    """Pressures of a climb with noise, run through the lines of main.cpp."""
    rng, ground = np.random.default_rng(1), 100200.0
    t = 0.02 * np.arange(1, 200)
    height = 30 * t + 4 * t**2
    pressure = (ground * (1 - height / 44330) ** 5.255 + rng.normal(0, 1.2, len(t))).astype(np.float32)
    theirs = firmware.climb(t, pressure, ground)

    like = dict(dtype=torch.float32)
    estimator, x = MahonyEstimator(dt=0.01).to(**like), upright().to(**like)
    memory = estimator.initial_memory(measurement([0, 0, 0], [0, 0, G], ground, **like), x)
    ours = []
    for p in pressure:
        for new in (0.0, 1.0):      # a sample every other tick
            nav, memory = estimator(x[:, :1], measurement([0, 0, 0], [0, 0, G], float(p), new, **like), x, memory)
        ours.append([float(nav.altitude), float(nav.velocity[0, 2])])
    np.testing.assert_allclose(ours, theirs, atol=1e-3)
    assert theirs[0, 1] == 0.0 and theirs[-1, 1] > 40.0


@needs_firmware
def test_running_at_the_control_rate_equals_the_firmware_at_6660_hz(firmware):
    """A second on the pad, then a 2 g boost with a rocking, slowly rolling rocket."""
    def attitude(t):
        on = torch.sigmoid((t - 1.0) / 0.05)
        return quat_from_euler(torch.cat([0.03 + 0.12 * on * torch.sin(4 * t), 0.02 + 0.1 * on * torch.sin(3 * t), 0.5 * on * (t - 1.0)], dim=-1))

    def position(t):
        since = 0.03 * torch.nn.functional.softplus((t - 1.0) / 0.03)
        return torch.cat([0 * t, 0 * t, 0.5 * 10.0 * since**2], dim=-1)

    motion, dt, n = RigidMotion(attitude, position), 0.01, 250
    fine = torch.arange(1, n * dt * 6660 + 1, dtype=F64).unsqueeze(-1) / 6660
    x, out = motion.at(fine)
    theirs = firmware.attitude(motion.attitude(torch.zeros(1, 1, dtype=F64))[0], x[:, S.OMEGA], out.specific_force_b, 1 / 6660)

    ep = EpisodeParams.nominal(1, dtype=F64)
    sensors = AvionicsSensors(Avionics(imu=Imu(rate=6660, bandwidth=3000, bits=24)), dt=dt)
    for steps in (1, 10):
        estimator, memory, worst = MahonyEstimator(dt=dt, steps=steps), None, 0.0
        for k in range(n + 1):
            t = torch.full((1, 1), k * dt, dtype=F64)
            x, out = motion.at(t)
            if memory is None:
                sensed = sensors.initial_memory(out, x, ep)
                memory = estimator.initial_memory(sensors.at_rest(t, out, x, ep, sensed), x)
            meas, sensed = sensors(t, out, x, ep, sensed)
            nav, memory = estimator(t, meas, x, memory)
            if k:
                reference = torch.tensor(theirs[None, round(k * dt * 6660) - 1], dtype=F64)
                worst = max(worst, float(2 * quat_error(nav.quat, reference)[0, :3].norm()))
        assert worst < 3e-4, f"{steps} steps per tick"


def test_heading_comes_from_the_launch_crew():
    """Gravity fixes the tilt only. Whatever the roll angle on the pad, the attitude starts out right."""
    estimator = MahonyEstimator(dt=0.01)
    for roll in (0.0, 1.0, 3.0):
        true = quat_mul(quat_exp(torch.tensor([[0.05, 0.02, 0.0]], dtype=F64)), quat_exp(torch.tensor([[0.0, 0.0, roll]], dtype=F64)))
        memory = estimator.initial_memory(measurement([0, 0, 0], G * quat_rotate_inv(true, UP)), upright(QUAT=true))
        np.testing.assert_allclose(quat_error(memory[:, :4], true)[0, :3], 0.0, atol=1e-12)


def test_altitude_counts_from_the_launch_site():
    """Also for an episode that starts in mid-flight, where the climb rate is known as well."""
    x = upright(POS=torch.tensor([3.0, 4.0, 60.0]), VEL=torch.tensor([1.0, 2.0, 35.0]))
    pressure = 95000.0
    estimator = MahonyEstimator(dt=0.01)
    memory = estimator.initial_memory(measurement([0, 0, 0], [0, 0, G], pressure), x)
    nav, _ = estimator(torch.zeros(1, 1), measurement([0, 0, 0], [0, 0, 20.0], pressure, 1.0), x, memory)
    np.testing.assert_allclose(nav.position[0], [0.0, 0.0, 60.0], atol=1e-9)
    np.testing.assert_allclose(nav.velocity[0], [0.0, 0.0, 35.0], atol=1e-9)
    assert float(pressure_altitude(torch.tensor(pressure), memory[0, 6])) == pytest.approx(60.0)


def test_a_boost_under_one_g_fools_the_filter():
    """What the gate cannot know: thrust of one weight along a leaning body axis looks like standing upright.

    The estimate decays with the time constant 1 / kp = 1 s while the rocket keeps its 10 degrees.
    """
    lean = quat_exp(torch.tensor([[math.radians(10), 0.0, 0.0]], dtype=F64))
    x, estimator = upright(QUAT=lean), MahonyEstimator(dt=0.01)
    memory = estimator.initial_memory(measurement([0, 0, 0], G * quat_rotate_inv(lean, UP)), x)
    for thrust, expected in ((1.3 * G, 10.0), (1.0 * G, 10.0 * math.exp(-1.0))):
        m = memory
        for _ in range(100):
            nav, m = estimator(torch.zeros(1, 1), measurement([0, 0, 0], [0, 0, thrust]), x, m)
        assert math.degrees(float(tilt_angle(nav.quat))) == pytest.approx(expected, rel=0.02)
