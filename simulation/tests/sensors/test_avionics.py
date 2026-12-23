"""The sensor suite as the control loop uses it."""

import pytest
import torch
from sensors.rigid_motion import RigidMotion, tumbling

from ember_sim.core.math3d import quat_conj, quat_log, quat_mul, quat_rotate_inv
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.spec.vehicle import Avionics

F64 = torch.float64
BOOST = RigidMotion(tumbling(5, size=0.1), lambda t: torch.cat([0 * t, 0 * t, 60.0 + 10 * t + 8 * t**2], dim=-1))
SENSORS = AvionicsSensors(Avionics(), dt=0.01, station=0.6)


def run(ep, ticks=6, seed=None, sensors=SENSORS):
    """Stack of everything measured, (ticks, B, 14), and the last memory."""
    dtype = ep.data.dtype
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    memory, rows = None, []
    for k in range(ticks):
        t = torch.full((5, 1), 0.01 * k, dtype=F64)
        x, out = BOOST.at(t)
        x = x.to(dtype)
        out.air = type(out.air)(*(getattr(out.air, f).to(dtype) for f in out.air.__dataclass_fields__))
        out.mass.cg, out.omega_dot, out.specific_force_b = out.mass.cg.to(dtype), out.omega_dot.to(dtype), out.specific_force_b.to(dtype)
        memory = sensors.initial_memory(out, x, ep) if memory is None else memory
        meas, memory = sensors(t.to(dtype), out, x, ep, memory, g)
        rows.append(torch.cat([meas.gyro, meas.accel, meas.pressure, meas.pressure_new, meas.gyro_mean, meas.accel_mean], dim=-1))
    return torch.stack(rows), memory


def test_all_randomness_comes_from_the_generator():
    ep = EpisodeParams.nominal(5, dtype=F64)
    torch.manual_seed(1)
    quiet = run(ep)[0]
    torch.manual_seed(2)
    torch.testing.assert_close(run(ep)[0], quiet, rtol=0, atol=0)
    torch.testing.assert_close(run(ep, seed=7)[0], run(ep, seed=7)[0], rtol=0, atol=0)
    assert (run(ep, seed=7)[0] - run(ep, seed=8)[0])[-1, :, 8:].abs().min() > 0, "every row and axis gets its own noise"
    without_white = run(ep.replace(sensor_noise_scale=0.0), seed=7)[0]
    torch.testing.assert_close(without_white, quiet, rtol=0, atol=1e-2)
    assert (without_white - quiet)[-1, :, 8:11].abs().min() > 0, "the bias drift is not white noise and stays"


def test_alignment_reads_weight_only_even_under_thrust():
    """An episode that starts in mid-flight must not level its attitude on the thrust."""
    ep = EpisodeParams.nominal(5, dtype=F64)
    x, out = BOOST.at(torch.full((5, 1), 0.2, dtype=F64))
    meas = SENSORS.at_rest(x[:, :1], out, x, ep, SENSORS.initial_memory(out, x, ep))
    torch.testing.assert_close(meas.accel, quat_rotate_inv(x[:, S.QUAT], torch.tensor([[0.0, 0.0, 9.80665]], dtype=F64).expand(5, 3)))
    assert out.specific_force_b.norm(dim=-1).min() > 20.0


def test_gradients_reach_every_sensor_parameter():
    ep = EpisodeParams(EpisodeParams.nominal(5, dtype=F64).replace(imu_misalign=0.01).data.requires_grad_(True))
    measured, memory = run(ep, seed=0)
    (measured.square().sum() + memory.square().sum()).backward()
    assert torch.isfinite(ep.data.grad).all()
    grad = EpisodeParams(ep.data.grad)
    for name in ("gyro_bias", "gyro_scale_error", "accel_bias", "imu_misalign", "baro_bias", "sensor_noise_scale"):
        assert getattr(grad, name).abs().min() > 0, name


def test_single_precision():
    sensors = AvionicsSensors(Avionics(), dt=0.01, station=0.6).to(torch.float32)
    measured, memory = run(EpisodeParams.nominal(5, dtype=torch.float32), sensors=sensors)
    assert measured.dtype == memory.dtype == torch.float32
    exact = run(EpisodeParams.nominal(5, dtype=F64))[0]
    # A converter step of the gyro is 1.1e-3 rad/s, of the accelerometer 4.8e-3 m/s^2; pressures have 1e-2 Pa left.
    torch.testing.assert_close(measured.double(), exact, rtol=0, atol=2e-2)


def test_memory_can_be_reset_row_by_row():
    ep = EpisodeParams.nominal(5, dtype=F64)
    _, memory = run(ep, seed=0)
    assert memory.shape == (5, SENSORS.memory_size)
    x, out = BOOST.at(torch.zeros(5, 1, dtype=F64))
    fresh = SENSORS.initial_memory(out, x, ep)
    mixed = torch.where(torch.tensor([[True], [False], [False], [False], [False]]), fresh, memory)
    meas = SENSORS(x[:, :1], out, x, ep, mixed)[0]
    torch.testing.assert_close(meas.gyro_mean[0], torch.zeros(3, dtype=F64), rtol=0, atol=1e-12)
    assert meas.gyro_mean[1:].abs().max() > 0.1, "rows that were not reset still turn back from where they were"


@pytest.mark.parametrize("dt", [0.002, 0.02])
def test_other_control_periods(dt):
    """The accumulated turn does not depend on how often it is read out."""
    sensors, ep = AvionicsSensors(Avionics(), dt=dt), EpisodeParams.nominal(5, dtype=F64)
    memory, turn = None, 0.0
    for k in range(round(0.2 / dt) + 1):
        x, out = BOOST.at(torch.full((5, 1), k * dt, dtype=F64))
        memory = sensors.initial_memory(out, x, ep) if memory is None else memory
        meas, memory = sensors(x[:, :1], out, x, ep, memory)
        turn = turn + dt * meas.gyro_mean
    start, end = BOOST.at(torch.zeros(5, 1, dtype=F64))[0], BOOST.at(torch.full((5, 1), 0.2, dtype=F64))[0]
    torch.testing.assert_close(turn, quat_log(quat_mul(quat_conj(start[:, S.QUAT]), end[:, S.QUAT])), rtol=0, atol=1e-3)
