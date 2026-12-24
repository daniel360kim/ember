"""compile_vehicle: every optional subsystem ends up in the dynamics."""

import math

import numpy as np
import pytest
import torch

from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.sim.vehicle import compass_direction, compile_vehicle, relocate
from ember_sim.spec import Airbrakes, EnvironmentSpec, FinControl, LaunchSpec, PhysicsOptions, ReactionWheel, Stage, VehicleSpec
from ember_sim.spec.vehicle import BodyTube, FinSet, InnerTube, MotorMount, NoseCone, Placement, Structure

F64 = torch.float64


@pytest.fixture
def atlas(root):
    return load_vehicle(root / "configs" / "vehicles" / "atlas.yaml")


def evaluate(plant, x=None, u=None, *, t=1.0, **blocks):
    """The plant at one instant, motors lit at t = 0, off the pad."""
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    ctx = ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))
    x = plant.layout.zeros(1, dtype=F64) if x is None else x
    for name, value in blocks.items():
        x[:, getattr(S, name) if hasattr(S, name) else plant.layout[name]] = torch.as_tensor(value, dtype=F64)
    return plant.evaluate(torch.full((1, 1), t, dtype=F64), x, torch.zeros(1, plant.controls.dim, dtype=F64) if u is None else u, ctx)


def finned(**kw) -> VehicleSpec:
    return VehicleSpec(name="test", stages=[Stage(
        body=[NoseCone(length=0.2, diameter=0.06), BodyTube(length=0.8, diameter=0.06)],
        parts=[FinSet(count=4, control=kw.pop("control", None))], motors=[MotorMount(motor="Estes F15")])], **kw)


def test_atlas_is_unstable_and_its_gimbal_can_right_it(atlas):
    plant = compile_vehicle(atlas).plant
    tilt = [math.sin(0.05), 0.0, 0.0, math.cos(0.05)]              # nose toward -y, flying straight up
    aero = evaluate(plant, QUAT=tilt, VEL=[0, 0, 25.0]).aero.moment_b[0, 0]
    assert aero > 0, "a finless rocket must be pushed further from the wind"
    push = evaluate(plant, QUAT=tilt, VEL=[0, 0, 25.0], GIMBAL=[0.0, -math.radians(5)]).thrust.moment_b[0, 0]
    assert push < 0 and abs(push) > 1.5 * aero


def test_airbrakes_reach_the_aerodynamics(atlas):
    plant = compile_vehicle(finned(airbrakes=Airbrakes(area=4e-3, cd=1.2, station=0.5))).plant
    drag = [-float(evaluate(plant, VEL=[0, 0, 40.0], airbrake=[d]).aero.force_b[0, 2]) for d in (0.0, 1.0)]
    q = 0.5 * float(evaluate(plant).air.density) * 40.0**2
    assert drag[1] - drag[0] == pytest.approx(q * 1.2 * 4e-3, rel=0.02)


def test_wheel_fins_and_brakes_share_the_state_without_clashing():
    spec = finned(control=FinControl(), airbrakes=Airbrakes(area=1e-3, station=0.5), reaction_wheel=ReactionWheel())
    plant = compile_vehicle(spec).plant
    assert plant.layout.dim == S.BASE + 4 + 1 + 2 and plant.controls.dim == 2 + 4 + 1 + 1
    out = evaluate(plant, VEL=[0, 0, 40.0], fins=[0.1] * 4)
    assert out.aero.moment_b[0, 2] > 0, "positive deflection of every fin rolls about +z"
    assert torch.isfinite(out.xdot).all()


def test_bending_mode_is_wired_to_thrust_and_sensors(atlas):
    plant = compile_vehicle(atlas.model_copy(update={"structure": Structure(flexible=True)})).plant
    still, bent = evaluate(plant, GIMBAL=[0.0, 0.0]), evaluate(plant, GIMBAL=[0.05, 0.0])
    push = bent.xdot[0, plant.layout["flex"]] - still.xdot[0, plant.layout["flex"]]
    assert push[2] > 0 and abs(push[3]) < 1e-9 * push[2]
    assert "flex_rate_imu" in bent.aux


def test_upper_stage_without_a_motor_coasts():
    top = Stage(name="payload", body=[NoseCone(length=0.2, diameter=0.06), BodyTube(length=0.3, diameter=0.06)])
    bottom = Stage(name="booster", body=[BodyTube(length=0.6, diameter=0.06)], parts=[FinSet()], motors=[MotorMount(motor="Estes F15")])
    v = compile_vehicle(VehicleSpec(name="two", stages=[top, bottom]), EnvironmentSpec(earth_rotation=False))
    assert [c.plant.propulsion.count for c in v.configurations] == [1, 0]
    out = evaluate(v.configurations[1].plant)
    np.testing.assert_allclose(out.accel_w[0], out.air.gravity_w[0], atol=1e-9)
    assert v.configurations[0].built.geometry.length == pytest.approx(v.configurations[1].built.geometry.length + 0.6)


def test_a_part_that_reaches_into_the_stage_below_fits():
    """Though it sticks out of what is left once that stage has dropped off."""
    top = Stage(name="payload", body=[NoseCone(length=0.2, diameter=0.06), BodyTube(length=0.3, diameter=0.06)],
                parts=[InnerTube(name="coupler", length=0.16, diameter=0.057, placement=Placement(offset=-0.08))])
    bottom = Stage(name="booster", body=[BodyTube(length=0.6, diameter=0.06)], motors=[MotorMount(motor="Estes F15")])
    assert compile_vehicle(VehicleSpec(name="two", stages=[top, bottom])).warnings == []
    assert compile_vehicle(VehicleSpec(name="one", stages=[top])).warnings == ["'coupler': reaches 80.0 mm past the tail"]


def test_bending_is_followed_until_a_stage_drops_off():
    """The measured frequency is that of the complete rocket. What is left of it is steered by nobody, and
    its mode, at a kilohertz here, would only slow the simulation down."""
    tube = dict(diameter=0.06, material="fiberglass")
    top = Stage(name="payload", body=[NoseCone(length=0.2, diameter=0.06), BodyTube(length=0.3, **tube)])
    bottom = Stage(name="booster", body=[BodyTube(length=0.6, **tube)], motors=[MotorMount(motor="Estes F15")])
    stiff = Structure(flexible=True, frequency_hz=33.0)
    stack, payload = (c.plant for c in compile_vehicle(VehicleSpec(name="two", stages=[top, bottom], structure=stiff)).configurations)
    bent = evaluate(stack, flex=[1.0, 0.0, 0.0, 0.0], t=0.0).xdot[0, stack.layout["flex"]]
    assert float(bent[2]) == pytest.approx(-(2 * math.pi * 33.0) ** 2)
    assert "flex" not in payload.layout
    glider = compile_vehicle(VehicleSpec(name="glider", stages=[top], structure=stiff)).plant
    assert "flex" in glider.layout, "a rocket may be flexible without any motor"


def test_a_relocated_vehicle_is_the_one_compiled_there(atlas):
    """With two stages and every optional subsystem, in the air and on the rail. The first one stays what it was."""
    spec = finned(control=FinControl(), airbrakes=Airbrakes(area=1e-3, station=0.5), reaction_wheel=ReactionWheel(), structure=Structure(flexible=True, frequency_hz=33.0))
    spec.stages.append(atlas.stages[0].model_copy(update={"name": "booster"}))
    here = (EnvironmentSpec(), LaunchSpec(mode="pad"), PhysicsOptions())
    there = (EnvironmentSpec(site={"elevation": 1500.0, "latitude_deg": 40.0}, wind={"model": "power_law", "speed": 6.0, "from_deg": 200.0},
                             turbulence={"model": "dryden", "intensity": 0.2}),
             LaunchSpec(mode="rail", rail_length=2.0, elevation_deg=80.0, azimuth_deg=30.0, rail_friction=0.1), PhysicsOptions(jet_damping=False))
    vehicle = compile_vehicle(spec, here[0], here[1], physics=here[2])
    for wanted, moved in ((there, relocate(vehicle, there[0], there[1], physics=there[2])), (here, vehicle)):
        reference = compile_vehicle(spec, wanted[0], wanted[1], physics=wanted[2])
        assert len(moved.configurations) == 2 and moved.warnings == reference.warnings and moved.spec is spec
        for a, b in zip(moved.configurations, reference.configurations):
            for on_rail in (0.0, 1.0):
                t, x, u, ctx = conditions(b.plant)
                ctx = ctx.replace(on_rail=ctx.on_rail * on_rail)
                torch.testing.assert_close(a.plant(t, x, u, ctx), b.plant(t, x, u, ctx), rtol=0, atol=0)
            assert (a.plant.guide is None) == (b.plant.guide is None)


def test_what_a_calibration_has_found_can_stand_in_the_vehicle_file(atlas):
    """It flies like the plain vehicle with these parameters. Those of a flight come on top: factors are multiplied, the rest is added."""
    plain = atlas.model_copy(deep=True, update={"structure": Structure(flexible=True)})
    found = plain.model_copy(deep=True)
    gimbal, found.aero.drag_factor = found.stages[0].motors[0].gimbal, 1.2
    gimbal.zero_deg, gimbal.travel = (0.5, -0.3), (1.12, 0.94)
    ours, theirs = (compile_vehicle(spec).plant for spec in (found, plain))
    t, x, u, ctx = conditions(ours)
    ep = ctx.ep.replace(gimbal_bias=[0.01, 0.02], gimbal_gain=[1.1, 0.9], ca_scale=0.95)
    both = ctx.ep.replace(gimbal_bias=[0.01 + math.radians(0.5), 0.02 - math.radians(0.3)], gimbal_gain=[1.12 * 1.1, 0.94 * 0.9], ca_scale=1.2 * 0.95)
    result = ours(t, x, u, ctx.replace(ep=ep))
    torch.testing.assert_close(result, theirs(t, x, u, ctx.replace(ep=both)), rtol=1e-11, atol=1e-11)
    assert not torch.allclose(result, theirs(t, x, u, ctx.replace(ep=ep)))
    assert "travel" in found.to_yaml() and "travel" not in plain.to_yaml() and "drag_factor" not in plain.to_yaml()


def conditions(plant, rows=8):
    """Rockets somewhere over the site, in all attitudes, some of them still on the rail if there is one."""
    generator = torch.Generator().manual_seed(1)
    draw = lambda n, spread: spread * torch.randn(rows, n, generator=generator, dtype=F64)  # noqa: E731
    quat = torch.nn.functional.normalize(draw(4, 1.0), dim=-1)
    x = torch.cat([draw(2, 30.0), draw(1, 100.0).abs(), quat, draw(3, 20.0), draw(3, 1.0), draw(plant.layout.dim - S.OMEGA.stop, 0.05)], dim=-1)
    return draw(1, 2.0).abs(), x, draw(plant.controls.dim, 0.05), plant.context(EpisodeParams.nominal(rows, dtype=F64), ignite=True)


def test_launch_direction_is_a_compass_bearing(atlas):
    np.testing.assert_allclose(compass_direction(80, 90), [math.cos(math.radians(80)), 0, math.sin(math.radians(80))], atol=1e-12)
    plant = compile_vehicle(atlas, launch=LaunchSpec(mode="rail", elevation_deg=85, azimuth_deg=0)).plant
    x = plant.launch_state(plant.context(EpisodeParams.nominal(1, dtype=F64)))
    assert x[0, 1] > 0 and abs(x[0, 0]) < 1e-9, "azimuth 0 leans north (+y)"


def test_one_diverged_row_does_not_stop_the_batch(atlas):
    plant = compile_vehicle(atlas).plant
    ctx = plant.context(EpisodeParams.nominal(3, dtype=F64), ignite=True)
    x = plant.layout.zeros(3, dtype=F64)
    x[1] = float("nan")
    out = plant(torch.ones(3, 1, dtype=F64), x, torch.zeros(3, 2, dtype=F64), ctx)
    assert torch.isfinite(out[[0, 2]]).all() and not torch.isfinite(out[1]).all()
