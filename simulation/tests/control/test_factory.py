"""Every controller type comes out of its specification ready to fly."""

import math

import numpy as np
import pytest
import torch
from control.flying import DT, F64, Team, atlas, atlas_spec, fly, loop_of, nominal

from ember_sim.control import factory
from ember_sim.control.base import NavState, Reference, ZeroController
from ember_sim.control.factory import build_controller
from ember_sim.control.indi import IndiController
from ember_sim.control.lqr import LqrController
from ember_sim.control.pid import PidController
from ember_sim.core.math3d import quat_exp, tilt_angle
from ember_sim.core.state import S
from ember_sim.spec import LaunchSpec, ReactionWheel
from ember_sim.spec.control import FirmwareSpec, IndiSpec, LqrSpec, MpcSpec, MppiSpec, NoController, PidSpec, PolicySpec


@pytest.fixture(scope="module")
def vehicle():
    return atlas()


def tick(controller, batch: int = 3, dtype=F64):
    quat = quat_exp(torch.full((batch, 3), 0.02, dtype=dtype))
    zero = quat.new_zeros(batch, 3)
    nav = NavState(quat.new_full((batch, 1), 1.0), quat, zero, zero, zero[:, :1], zero, zero)
    return controller(nav, Reference(quat_exp(zero), zero), controller.initial_memory(batch, dtype=dtype))


@pytest.mark.parametrize("spec, kind", [(NoController(), ZeroController), (PidSpec(), PidController), (PidSpec(schedule="authority"), PidController),
                                        (LqrSpec(), LqrController), (LqrSpec(include_actuator=False), LqrController), (IndiSpec(), IndiController)])
def test_builds_every_type_for_the_plant_it_steers(spec, kind):
    """Extra inputs of the plant get zeros, and the controller follows the precision of the vehicle."""
    wheeled = atlas_spec()
    wheeled.reaction_wheel = ReactionWheel()
    v = atlas(spec=wheeled).to(torch.float32)
    controller = build_controller(spec, v, dt=0.02)
    command, memory = tick(controller, dtype=torch.float32)
    assert isinstance(controller, kind) and controller.dt == 0.02
    assert command.shape == (3, 3) and command.dtype == torch.float32 and memory.shape == (3, controller.memory_size)
    assert torch.all(command[:, 2:] == 0.0) and (kind is ZeroController) == bool(torch.all(command == 0.0))


@pytest.mark.parametrize("spec", [PidSpec(schedule="authority"), LqrSpec(), IndiSpec()])
def test_commands_have_finite_gradients_also_when_upright(vehicle, spec):
    controller = build_controller(spec, vehicle, dt=DT)
    quat, omega = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64, requires_grad=True), torch.zeros(1, 3, dtype=F64, requires_grad=True)
    zero = torch.zeros(1, 3, dtype=F64)
    memory, total = controller.initial_memory(1, dtype=F64), 0.0
    for _ in range(3):
        command, memory = controller(NavState(zero[:, :1], quat, omega, zero, zero[:, :1], zero, zero), Reference(quat.detach(), zero), memory)
        total = total + command.sum()
    slopes = torch.autograd.grad(total, (quat, omega), materialize_grads=True)
    assert all(torch.isfinite(s).all() for s in slopes) and slopes[0].abs().sum() > 0


def test_a_policy_is_found_from_the_folder_of_the_configuration(vehicle, tmp_path):
    from ember_sim.learn.policy import ActorNet, PolicyController, build_interface, save_policy, vehicle_facts
    from ember_sim.spec.training import PolicyNetSpec

    spec = PolicyNetSpec(hidden=[8])
    interface = build_interface(spec, vehicle_facts(vehicle, dt=DT))
    trained = PolicyController(ActorNet(spec, interface.obs_dim, interface.act_dim), interface)
    (tmp_path / "policies").mkdir()
    save_policy(tmp_path / "policies" / "best.pt", trained)
    controller = build_controller(PolicySpec(checkpoint="policies/best.pt"), vehicle, dt=DT, base_dir=tmp_path)
    np.testing.assert_allclose(tick(controller)[0].detach(), tick(trained.double())[0].detach())
    with pytest.raises(ValueError, match="trained at 100 Hz, but the flight computer of 'Atlas' runs at 50 Hz"):
        build_controller(PolicySpec(checkpoint="policies/best.pt"), vehicle, dt=0.02, base_dir=tmp_path)


@pytest.mark.parametrize("spec", [MpcSpec(), MppiSpec(), FirmwareSpec()])
def test_a_type_without_implementation_is_named(vehicle, monkeypatch, spec):
    monkeypatch.setitem(factory.CONTROLLERS, spec.type, ("ember_sim.control.nowhere", "Missing"))
    with pytest.raises(NotImplementedError, match="ember_sim.control.nowhere"):
        build_controller(spec, vehicle, dt=DT)


def test_a_rocket_without_thrust_vectoring_has_nothing_to_steer_with():
    spec = atlas_spec()
    spec.stages[0].motors[0].gimbal = None
    for controller in (PidSpec(), LqrSpec(), IndiSpec()):
        with pytest.raises(ValueError, match="give one of its motors a gimbal or use the controller type 'none'"):
            build_controller(controller, atlas(spec=spec), dt=DT)


STEERING = {"scheduled pid": PidSpec(schedule="authority"), "pid": PidSpec(), "lqr": LqrSpec(), "indi": IndiSpec()}


def test_all_of_them_fly_the_atlas_from_a_crooked_start_in_wind():
    """From the pad, 5 degrees off the vertical in all four directions, through 4 m/s of wind at eye level, with
    the sensors and the attitude filter of the flight computer, until the motor is spent. Nobody at the
    controls means it falls over."""
    v = atlas(4.0, LaunchSpec(mode="pad"))
    team = Team([build_controller(spec, v, dt=DT) for spec in [*STEERING.values(), NoController()]], each=4)
    tilt = math.radians(5) * torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=F64).repeat(5, 1)
    states = fly(v, loop_of(v, team, "mahony"), nominal(20, launch_tilt=tilt), 3.36, generator=torch.Generator().manual_seed(0))
    tilts = np.degrees(tilt_angle(states[..., S.QUAT])[..., 0].numpy()).reshape(len(states), 5, 4)
    assert tilts[0].min() > 4.9 and tilts[:, 4].max(axis=0).min() > 90.0
    worst = dict(zip(STEERING, tilts[100:].max(axis=(0, 2))))
    assert max(worst.values()) < 3.5 and worst["indi"] < 1.2 and worst["lqr"] < worst["pid"], worst
    assert (states[-1, :16, 2] > 55.0).all(), "it should have climbed"
