"""A mount that one servo turns about the axis of the rocket and in which the other tilts the motor."""

import math
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from ember_sim.control.linearize import burn_model, reference_plant
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.actuators import GimbalServo, PolarServo, gimbal_servo
from ember_sim.sim.loop import ActuatorChain
from ember_sim.sim.mission import run_mission
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import MissionSpec, VehicleSpec
from ember_sim.spec.vehicle import Gimbal, PolarMount

CONFIGS = Path(__file__).parents[2] / "configs"
DEG = math.pi / 180.0
DT = 0.01


def polar(limit_deg=8.0, **mount) -> Gimbal:
    return Gimbal(pivot=0.07, limit_deg=limit_deg, mount=PolarMount(**mount))


def nominal(count=1) -> EpisodeParams:
    return EpisodeParams.nominal(count, dtype=torch.float64)


class Commands:
    """What reaches the servos of a mount, tick by tick, in degrees."""

    def __init__(self, gimbal: Gimbal):
        self.gimbal, self.chain, self.servo = gimbal, ActuatorChain(gimbal, dt=DT), PolarServo(gimbal)
        self.memory = self.chain.initial_memory(1, dtype=torch.float64)

    def send(self, x: float, y: float, seconds: float = DT) -> tuple[float, float]:
        for _ in range(round(seconds / DT)):
            self.angles, self.memory = self.chain(torch.tensor([[x, y]], dtype=torch.float64) * DEG, nominal(), self.memory)
        turned, tilt = self.angles[0].tolist()
        return (turned + self.servo.rest) / DEG, tilt / DEG

    def thrust(self) -> list[float]:
        return (self.servo.deflection(self.angles) / DEG)[0].tolist()


@pytest.mark.parametrize("wanted", [(3.0, 0.0), (3.0, 3.0), (-3.0, 3.0), (-4.0, 0.0), (1.0, -5.0), (0.0, 6.0)])
def test_every_direction_is_reached_within_half_a_turn(wanted):
    mount = Commands(polar())
    rotation, _ = mount.send(*wanted, seconds=0.5)
    assert -90.0 <= rotation <= 90.0
    assert mount.thrust() == pytest.approx(wanted, abs=1e-6)


def test_the_other_side_takes_no_turn():
    mount = Commands(polar())
    mount.send(3.0, 3.0, seconds=0.5)
    assert mount.send(-3.0, -3.0) == pytest.approx((45.0, -math.hypot(3.0, 3.0)))


def test_the_tilt_stops_on_a_circle():
    rotation, tilt = Commands(polar(limit_deg=8.0)).send(8.0, 8.0, seconds=0.5)
    assert (rotation, tilt) == pytest.approx((45.0, 8.0))


def test_a_mount_that_turns_pushes_only_as_far_as_it_points():
    mount = Commands(polar(rate_limit_deg_s=400.0))
    mount.send(5.0, 0.0, seconds=0.1)
    rotation, tilt = mount.send(0.0, 5.0)
    assert rotation == pytest.approx(4.0), "a tick at 400 degrees per second"
    assert tilt == pytest.approx(5.0 * math.sin(4.0 * DEG))
    assert mount.send(0.0, 5.0, seconds=0.3) == pytest.approx((90.0, 5.0))


def test_small_commands_do_not_turn_it():
    mount = Commands(polar(hold_deg=0.25))
    assert mount.send(0.1, 0.2, seconds=0.5) == pytest.approx((0.0, 0.1))
    assert mount.send(0.0, 0.3, seconds=0.5) == pytest.approx((90.0, 0.3))


def test_it_waits_at_a_stop_before_it_swings_round():
    mount = Commands(polar(overrun_deg=20.0))
    toward = lambda angle: (5.0 * math.cos(angle * DEG), 5.0 * math.sin(angle * DEG))  # noqa: E731
    mount.send(*toward(85.0), seconds=0.5)
    assert mount.send(*toward(105.0), seconds=0.5) == pytest.approx((90.0, 5.0 * math.cos(15.0 * DEG)))
    assert mount.send(*toward(115.0), seconds=0.6) == pytest.approx((-65.0, -5.0))


def test_a_servo_with_less_than_half_a_turn_leaves_a_gap():
    mount = Commands(polar(range_deg=(-60.0, 60.0)))
    assert mount.send(0.0, 5.0, seconds=0.5) == pytest.approx((60.0, 5.0 * math.sin(60.0 * DEG)))


def test_a_mount_rests_where_its_range_allows():
    mount = Commands(polar(range_deg=(30.0, 210.0)))
    assert mount.send(0.0, 0.0) == pytest.approx((30.0, 0.0))
    mount.send(5.0, 0.0, seconds=0.6)
    assert mount.thrust() == pytest.approx([5.0, 0.0], abs=1e-6) or mount.thrust()[0] > 4.0


def test_gradients_exist_at_no_command():
    chain = ActuatorChain(polar(), dt=DT)
    command = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    out, _ = chain(command, nominal(), chain.initial_memory(1, dtype=torch.float64))
    slope, = torch.autograd.grad(out.sum(), command)
    assert torch.isfinite(slope).all()


def test_the_motion_of_the_nozzle_is_the_derivative_of_its_place():
    servo, ep = PolarServo(polar(range_deg=(-80.0, 100.0)).model_copy(update={"travel": (1.1, 0.9)})), nominal()
    angle, rate, accel = (torch.tensor([v], dtype=torch.float64) for v in ((0.6, 0.1), (5.0, -1.2), (40.0, 9.0)))
    at = lambda t: servo.nozzle(angle + rate * t + 0.5 * accel * t * t, ep)  # noqa: E731
    h = 1e-4
    velocity, change = servo.motion(angle, rate, accel, ep)
    assert torch.allclose(velocity, (at(h) - at(-h)) / (2 * h), atol=1e-6)
    assert torch.allclose(change, (at(h) - 2 * at(0.0) + at(-h)) / h**2, atol=1e-5)


def test_the_range_has_to_be_one():
    for wrong in ((90.0, -90.0), (0.0, 0.0), (-200.0, 200.0)):
        with pytest.raises(ValidationError, match="rotation"):
            PolarMount(range_deg=wrong)


def atlas(**changes) -> VehicleSpec:
    spec = VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml")
    gimbal = spec.stages[0].motors[0].gimbal
    for name, value in changes.items():
        setattr(gimbal, name, value)
    return spec


def test_files_without_a_mount_have_crossed_axes_and_a_polar_one_survives_a_file(tmp_path):
    assert type(gimbal_servo(atlas().stages[0].motors[0].gimbal)) is GimbalServo
    spec = atlas(mount=PolarMount(range_deg=(-80.0, 80.0)))
    spec.to_yaml(tmp_path / "polar.yaml")
    assert VehicleSpec.from_yaml(tmp_path / "polar.yaml") == spec


def test_controllers_are_designed_for_crossed_axes():
    crossed, turned = compile_vehicle(atlas()), compile_vehicle(atlas(mount=PolarMount()))
    assert turned.plant.servo.polar and not reference_plant(turned).servo.polar
    assert reference_plant(crossed) is crossed.plant
    a, b = burn_model(crossed, 3), burn_model(turned, 3)
    assert a.states == b.states and a.b == pytest.approx(b.b)


def test_a_turning_mount_rolls_the_rocket_the_other_way():
    vehicle = compile_vehicle(atlas(mount=PolarMount(spin_inertia=2e-5)))
    plant, ep = vehicle.plant, nominal()
    x = plant.layout.zeros(1, dtype=torch.float64)
    x[:, S.POS.stop - 1] = 50.0
    u = torch.zeros(1, plant.controls.dim, dtype=torch.float64)
    ctx = plant.context(ep)
    ctx = ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))
    u[:, 0] = 1.0
    out = plant.evaluate(torch.zeros(1, 1, dtype=torch.float64), x, u, ctx)
    turning = out.xdot[0, S.GIMBAL_RATE.start]
    assert turning > 0
    assert float(out.omega_dot[0, 2] * out.mass.inertia[0, 2, 2]) == pytest.approx(-2e-5 * float(turning), rel=1e-6)


def _hop(mount, limit_deg) -> "object":
    spec = MissionSpec.from_yaml(CONFIGS / "missions" / "atlas-hop.yaml")
    return run_mission(spec.model_copy(update={"vehicle": atlas(limit_deg=limit_deg, **({"mount": mount} if mount else {}))}), base_dir=CONFIGS / "missions").nominal


@pytest.mark.slow
def test_an_infinitely_quick_mount_flies_like_crossed_axes():
    ideal, crossed = _hop(PolarMount(rate_limit_deg_s=1e5, time_constant=0.002, hold_deg=0.0), 8.0), _hop(None, 8.0)
    assert ideal.summary["apogee"] == pytest.approx(crossed.summary["apogee"], rel=0.02)
    assert {"mount_rotation", "mount_tilt"} <= ideal.data.keys() and "mount_rotation" not in crossed.data
