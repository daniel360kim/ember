"""The PID against the firmware it copies, and in the frame of the simulator."""

import math

import numpy as np
import pytest
import torch
from control.firmware_pid import COMPILER, FIRMWARE, FirmwarePid, compile_firmware
from control.flying import DT, F64, atlas, atlas_spec, loop_of, nominal

from ember_sim.control.base import NavState, Reference
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.control.linearize import burn_model
from ember_sim.control.pid import PidController, tilt_vector
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import quat_exp, quat_mul, quat_rotate
from ember_sim.core.state import S
from ember_sim.spec.control import PidSpec

LIMITS = dict(integral_limit=math.radians(2.0), limit=math.radians(5.0), dt=DT)


@pytest.fixture(scope="module")
def vehicle():
    return atlas()


def navigation(quat, time: float = 1.0) -> NavState:
    quat = torch.as_tensor(quat, dtype=F64).reshape(-1, 4)
    zero = quat.new_zeros(len(quat), 3)
    return NavState(quat.new_full((len(quat), 1), time), quat, zero, zero, zero[:, :1], zero, zero)


def upright(nav: NavState) -> Reference:
    return HoldVertical()(nav, nav.quat)


def turned(x: float, y: float, roll: float = 0.0):
    """Tilted about the world axes x and y, after rolling."""
    return quat_mul(quat_exp(torch.tensor([[x, y, 0.0]], dtype=F64)), quat_exp(torch.tensor([[0.0, 0.0, roll]], dtype=F64)))


@pytest.mark.skipif(COMPILER is None or not FIRMWARE.is_dir(), reason="needs g++ and the firmware sources")
def test_every_tick_agrees_with_the_compiled_firmware(tmp_path):
    """A wild ride through every branch: both clamps, the first tick, both signs of the quaternion, three turns of roll."""
    gains = 0.8, 0.9, 0.15
    ours, theirs = PidController(*gains, **LIMITS), FirmwarePid(compile_firmware(tmp_path), *gains, DT)
    rng, ticks = np.random.default_rng(3), 900
    walk = np.cumsum(rng.normal(0, 0.006, (ticks, 2)), axis=0)
    slow = 0.12 * np.sin(np.arange(ticks)[:, None] * [0.006, 0.0085])
    commands, a, b = [], ours.initial_memory(1, dtype=F64), theirs.initial_memory(1, dtype=F64)
    for (x, y), roll in zip(slow + 0.3 * walk, np.linspace(0.0, 6.0 * math.pi, ticks)):
        nav = navigation(rng.choice([-1.0, 1.0]) * turned(x, y, roll))
        (u, a), (v, b) = ours(nav, upright(nav), a), theirs(nav, None, b)
        commands.append([u[0].detach().numpy(), v[0].numpy()])
    commands = np.degrees(commands)
    assert np.mean(np.abs(commands[:, 0]) > 4.999) > 0.02, "should reach the output limit"
    assert np.abs(commands).max() <= 5.0 + 1e-5
    np.testing.assert_allclose(commands[:, 0], commands[:, 1], atol=2e-4)       # degrees, from single precision


def test_command_turns_the_nose_back(vehicle):
    """Through the real plant, because a sign error here is what loses a rocket."""
    pid = PidController.from_spec(PidSpec(ki=0.0), vehicle, dt=DT)
    ctx = vehicle.plant.context(nominal(2), ignite=True)
    ctx = ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))
    nav = navigation(torch.cat([turned(0.05, 0.0), turned(0.0, 0.05)]))
    command, _ = pid(nav, upright(nav), pid.initial_memory(2, dtype=F64))
    x = vehicle.plant.layout.zeros(2, dtype=F64)
    x[:, S.QUAT], x[:, S.GIMBAL] = nav.quat, command[:, :2]
    out = vehicle.plant.evaluate(nav.time, x, command, ctx)
    assert out.omega_dot[0, 0] < -1.0 and out.omega_dot[1, 1] < -1.0
    np.testing.assert_allclose(command[0].tolist(), [0.0, -0.8 * math.sin(0.05)], atol=1e-9)
    np.testing.assert_allclose(command[1].tolist(), [0.8 * math.sin(0.05), 0.0], atol=1e-9)


def test_the_push_points_the_same_way_however_the_rocket_has_rolled():
    pid = PidController(0.8, 0.0, 0.0, **LIMITS)
    for roll in (0.7, 2.0, 3.1, -2.5):
        nav = navigation(torch.cat([turned(0.04, -0.03), turned(0.04, -0.03, roll)]))
        command, _ = pid(nav, upright(nav), pid.initial_memory(2, dtype=F64))
        push = quat_rotate(nav.quat, torch.nn.functional.pad(command, (0, 1)))
        torch.testing.assert_close(push[1], push[0], atol=1e-4, rtol=0)


def test_only_the_direction_of_the_nose_is_an_error():
    """A reference with another roll angle asks for nothing that a gimbal could do."""
    nav = navigation(torch.cat([turned(0.0, 0.0, 1.0), turned(0.1, 0.0, 1.0)]))
    ref = Reference(quat_exp(torch.zeros(2, 3, dtype=F64)), torch.zeros(2, 3, dtype=F64))
    tilt = tilt_vector(nav, ref)
    np.testing.assert_allclose(tilt[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(tilt[1], [2 * math.sin(0.05) * math.cos(1.0), -2 * math.sin(0.05) * math.sin(1.0)], atol=1e-12)


def test_authority_schedule_keeps_the_loop_gain_constant(vehicle):
    pid = PidController.from_spec(PidSpec(schedule="authority"), vehicle, dt=DT)
    gains, model = pid.gain_schedule(), burn_model(vehicle, 25)
    loop_gain = np.interp(model.time, gains["time"], gains["kp"]) * model.authority().mean(axis=1)
    assert model.authority().max() > 1.5 * model.authority().min()
    np.testing.assert_allclose(loop_gain, loop_gain.mean(), rtol=0.03)
    assert np.trapezoid(gains["kp"], gains["time"]) / np.ptp(gains["time"]) == pytest.approx(0.8, rel=0.05), "gains should keep their size on average"
    np.testing.assert_allclose(gains["kd"] / gains["kp"], 0.15 / 0.8)

    at = lambda t: pid(navigation(turned(0.02, 0.0), t), upright(navigation(turned(0.02, 0.0))), pid.initial_memory(1, dtype=F64))[0][0, 1].item()  # noqa: E731
    assert at(0.42) / at(2.0) == pytest.approx(np.interp(0.42, gains["time"], gains["kp"]) / np.interp(2.0, gains["time"], gains["kp"]), rel=0.01)


def test_gains_can_be_tuned_by_gradient_and_row_by_row():
    vehicle = atlas(spec=atlas_spec(backlash_deg=0.0))
    pid = PidController.from_spec(PidSpec(), vehicle, dt=DT)
    loop, plant = loop_of(vehicle, pid), vehicle.plant

    def cost(gains: dict[str, torch.Tensor], batch: int) -> torch.Tensor:
        """Squared tilt over a tenth of a second from two degrees."""
        ctx = plant.context(nominal(batch), ignite=True)
        ctx = ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))
        t, u = torch.full((batch, 1), 1.0, dtype=F64), torch.zeros(batch, 2, dtype=F64)
        x = plant.layout.zeros(batch, dtype=F64)
        x[:, S.QUAT], x[:, S.VEL.stop - 1] = turned(math.radians(2), 0.0), 11.0
        memory, total = pid.initial_memory(batch, dtype=F64), 0.0
        line = loop.chain.initial_memory(batch, dtype=F64)
        for _ in range(10):
            nav = NavState(t, x[:, S.QUAT], x[:, S.OMEGA], x[:, S.VEL], x[:, 2:3], x[:, S.VEL], x[:, S.POS])
            command, memory = torch.func.functional_call(pid, gains, (nav, upright(nav), memory))
            u, line = loop.chain(command, ctx.ep, line)
            x = rk4_step(lambda time, state: plant(time, state, u, ctx), t, x, DT)
            t = t + DT
            total = total + (1e3 * x[:, 3:5]).square().sum(-1)
        return total

    cost(dict(pid.named_parameters()), 1).sum().backward()
    slope = {name: p.grad.item() for name, p in pid.named_parameters()}
    h, names = 1e-3, ("kp", "ki", "kd")
    each = {name: torch.tensor([[getattr(pid, name).item() + h * (i // 2 == k) * (-1) ** i] for i in range(6)], dtype=F64) for k, name in enumerate(names)}
    with torch.no_grad():
        rows = cost(each, 6)
    for k, name in enumerate(names):
        assert slope[name] == pytest.approx(((rows[2 * k] - rows[2 * k + 1]) / (2 * h)).item(), rel=1e-4), name
    assert slope["kp"] < 0, "from rest, more gain means less tilt"
