"""What the plant and the learning code rely on: signs, invariances, parameters, gradients, batching."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_model_shapes import air, fin_set, loads, model_rocket, rocket
from torch.utils._python_dispatch import TorchDispatchMode

from ember_sim.aero import AeroDatabase, AeroForces, AeroPoint, build_aero, static_coefficients
from ember_sim.core.params import EpisodeParams
from ember_sim.core.types import AirState
from ember_sim.geometry.model import DragItem, VehicleGeometry
from ember_sim.spec.vehicle import AeroOptions, FinControl

F64 = torch.float64


@pytest.fixture(scope="module")
def finned() -> AeroForces:
    return build_aero(model_rocket())


@pytest.fixture(scope="module")
def steered() -> AeroForces:
    return build_aero(model_rocket(count=4, control=FinControl()))


def random_flight(rows: int, seed: int = 0):
    """Velocities of every direction between Mach 0.01 and 2, body rates and an offset CG."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(rows, 3, dtype=F64, generator=g)
    v = v / v.norm(dim=1, keepdim=True) * 340.0 * 10.0 ** (torch.rand(rows, 1, dtype=F64, generator=g) * 2.3 - 2.0)
    return v, 3.0 * torch.randn(rows, 3, dtype=F64, generator=g), torch.tensor([2e-3, -1e-3, 0.21], dtype=F64).expand(rows, 3)


# -- interface ---------------------------------------------------------------------------------


def test_output_shapes_and_logged_quantities(finned):
    out = loads(finned, 50.0 * torch.eye(3, dtype=F64))
    assert out.force_b.shape == out.moment_b.shape == (3, 3)
    assert set(out.aux) == {"alpha", "mach", "dynamic_pressure", "cn", "ca", "cp"}
    assert all(a.shape == (3, 1) for a in out.aux.values())
    q = 0.5 * 1.2 * 50.0**2
    np.testing.assert_allclose(out.aux["dynamic_pressure"], q, rtol=1e-6)
    np.testing.assert_allclose(torch.rad2deg(out.aux["alpha"]).flatten(), [90.0, 90.0, 0.0], atol=1e-2)


def test_aux_describes_the_loads(finned):
    """Coefficients and centre of pressure in the log reproduce force and moment."""
    v = torch.tensor([[12.0, 5.0, 60.0]], dtype=F64)
    out = loads(finned, v, cg=(0.0, 0.0, 0.2))
    q_s = float(out.aux["dynamic_pressure"]) * finned.ref_area
    normal = float(out.force_b[0, :2].norm())
    assert normal == pytest.approx(q_s * float(out.aux["cn"]), rel=1e-6)
    assert float(-out.force_b[0, 2]) == pytest.approx(q_s * float(out.aux["ca"]), rel=1e-6)
    assert float(out.moment_b[0, :2].norm()) == pytest.approx(normal * abs(float(out.aux["cp"]) - 0.2), rel=1e-4)


def test_float32_matches_float64(finned):
    single = copy.deepcopy(finned).to(torch.float32)
    v, w, cg = random_flight(500)
    a = loads(finned, v, w, cg)
    b = single.loads(air(500, dtype=torch.float32), v.float(), w.float(), cg.float(), EpisodeParams.nominal(500, dtype=torch.float32),
                     exhaust_area=torch.zeros(500, 1))
    assert b.force_b.dtype == torch.float32
    assert float(((b.force_b - a.force_b).norm(dim=1) / a.force_b.norm(dim=1)).max()) < 5e-6
    assert float(((b.moment_b - a.moment_b).norm(dim=1) / a.moment_b.norm(dim=1)).max()) < 5e-5


def test_rows_are_independent(finned):
    """Every row alone gives what it gives in a batch, and a diverged one spoils only itself."""
    v, w, cg = random_flight(6)
    together = loads(finned, v, w, cg)
    for i in range(6):
        alone = loads(finned, v[i], w[i], cg[i])
        np.testing.assert_allclose(alone.force_b[0], together.force_b[i], rtol=1e-12)
        np.testing.assert_allclose(alone.moment_b[0], together.moment_b[i], rtol=1e-9, atol=1e-15)
    broken = v.clone()
    broken[2], broken[4] = float("nan"), float("inf")
    out = loads(finned, broken, w, cg)
    good = [0, 1, 3, 5]
    assert not torch.isfinite(out.force_b[2]).any()
    np.testing.assert_array_equal(out.force_b[good], together.force_b[good])


def test_work_per_step_does_not_depend_on_the_rocket():
    """No loops over fins or strips: the number of tensor operations is fixed, about 250 with fins."""
    class Counter(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.calls += 1
            return func(*args, **(kwargs or {}))

    def calls(g, strips):
        model = build_aero(g, AeroOptions(strips=strips))
        v, w, cg = random_flight(2)
        state, ep, none = air(2), EpisodeParams.nominal(2, dtype=F64), torch.zeros(2, 1, dtype=F64)
        with Counter() as c:
            model.loads(state, v, w, cg, ep, exhaust_area=none)
        return c.calls

    few, many = calls(model_rocket(count=3), 12), calls(model_rocket(count=8), 120)
    assert few == many < 300


# -- physics every rocket obeys ----------------------------------------------------------------


def test_air_only_takes_energy(finned):
    """Without rotation, power is never positive whatever the direction of flight."""
    v, _, _ = random_flight(2000)
    power = (loads(finned, v).force_b * v).sum(1)
    assert float(power.max()) < 0.0


def test_turning_everything_about_the_axis(finned):
    """Turning flow and rates by 120 deg about a rocket with three fins turns the loads."""
    v, w, _ = random_flight(50)
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    turn = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=F64)
    cg = (0.0, 0.0, 0.2)
    a, b = loads(finned, v, w, cg), loads(finned, v @ turn.T, w @ turn.T, cg)
    scale = a.force_b.norm(dim=1, keepdim=True)
    np.testing.assert_allclose(b.force_b / scale, a.force_b @ turn.T / scale, atol=1e-9)
    np.testing.assert_allclose(b.moment_b / scale, a.moment_b @ turn.T / scale, atol=1e-9)


def test_mirrored_flow_mirrors_the_loads(finned):
    """Reflection in the plane of a fin turns the loads into their mirror image, at any speed and rate."""
    v, w, cg = random_flight(200, seed=5)
    mirror = torch.tensor([1.0, -1.0, 1.0], dtype=F64)              # rates and moments are pseudovectors
    cg = cg * torch.tensor([1.0, 0.0, 1.0], dtype=F64)
    a, b = loads(finned, v, w, cg), loads(finned, v * mirror, -w * mirror, cg)
    np.testing.assert_allclose(b.force_b * mirror, a.force_b, atol=1e-12 * float(a.force_b.abs().max()))
    np.testing.assert_allclose(-b.moment_b * mirror, a.moment_b, atol=1e-12 * float(a.moment_b.abs().max()))


@pytest.mark.parametrize("control, cant", [(None, 0.0), (None, 0.03), (FinControl(), 0.0)])
def test_a_ring_may_come_as_several_sets(control, cant):
    """Four fins described one by one or as two pairs fly, roll and steer like one set of four."""
    whole = model_rocket(count=4, control=control, cant=cant)
    fin = whole.fins[0]
    v, w, cg = random_flight(50)
    deflection = {"fin_deflection": [0.05, -0.02, 0.01, 0.03]} if control else {}
    expected = loads(build_aero(whole), v, w, cg, **deflection)
    for size in (1, 2):
        split = model_rocket()
        split.fins = [replace(fin, count=size, rotation=k * np.pi / 2) for k in range(4 // size)]
        order = {"fin_deflection": [0.05, 0.01, -0.02, 0.03]} if control and size == 2 else deflection
        out = loads(build_aero(split), v, w, cg, **order)
        np.testing.assert_allclose(out.force_b, expected.force_b, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(out.moment_b, expected.moment_b, rtol=1e-9, atol=1e-9)


def test_moments_are_taken_about_the_cg(finned):
    """Moving the reference point moves the moment by r x F, when nothing rotates."""
    v, _, _ = random_flight(50)
    here, there = np.array([0.0, 0.0, 0.1]), np.array([3e-3, -2e-3, 0.25])
    a, b = loads(finned, v, cg=here), loads(finned, v, cg=there)
    np.testing.assert_allclose(a.force_b, b.force_b, rtol=1e-12)
    np.testing.assert_allclose(b.moment_b, a.moment_b.numpy() + np.cross(here - there, a.force_b), rtol=1e-8, atol=1e-12)


def test_loads_are_smooth_over_all_angles(finned):
    """No steps between nose first and tail first, at any roll angle."""
    alpha = np.radians(np.linspace(0.0, 180.0, 721))
    for phi in (0.0, 0.4):
        c = static_coefficients(finned, 0.1, alpha, phi=phi)
        for name in ("cn", "ca", "cm"):
            assert np.abs(np.diff(c[name])).max() < 0.02 * np.abs(c[name]).max(), name


def test_fins_stabilize_and_bare_bodies_tumble(finned):
    """With the CG ahead of the fins a disturbance is turned back; without fins it grows."""
    v, cg = (2.0, 0.0, 60.0), (0.0, 0.0, 0.2)
    bare = build_aero(rocket(0.1, 0.025, 0.3))
    # Drifting toward +x, a stable rocket turns its nose toward +x: a positive moment about y.
    assert float(loads(finned, v, cg=cg).moment_b[0, 1]) > 0.0 > float(loads(bare, v, cg=cg).moment_b[0, 1])


def test_rates_are_damped(finned):
    for axis in range(3):
        for speed in (60.0, -60.0):
            w = np.zeros(3)
            w[axis] = 2.0
            assert float(loads(finned, (0.0, 0.0, speed), w, (0.0, 0.0, 0.2)).moment_b[0, axis]) < 0.0


# -- fins that steer ---------------------------------------------------------------------------


def test_cant_and_deflection_spin_the_same_way(steered):
    """A positive angle turns the leading edges toward increasing roll angle and spins about +z;
    a little deflection on every fin does what the same cant does."""
    angle = 0.03
    canted = loads(build_aero(model_rocket(count=4, cant=angle)), (0.0, 0.0, 80.0))
    turned = loads(steered, (0.0, 0.0, 80.0), fin_deflection=[angle] * 4)
    assert float(canted.moment_b[0, 2]) > 0.0
    np.testing.assert_allclose(turned.moment_b, canted.moment_b, rtol=1e-9, atol=1e-12)
    assert float(turned.force_b[0, 2]) < float(loads(steered, (0.0, 0.0, 80.0)).force_b[0, 2]), "lift of a deflected fin leans aft"


def test_deflection_pitches_and_yaws(steered):
    """Fin k sits at roll angle 90 k deg and is pushed toward increasing roll angle. Pushing the
    fins at 0 and 180 deg toward +y turns a rocket with tail fins about +x."""
    a = 0.05
    cg = (0.0, 0.0, 0.2)
    pitch = loads(steered, (0.0, 0.0, 80.0), cg=cg, fin_deflection=[a, 0.0, -a, 0.0])
    assert float(pitch.force_b[0, 1]) > 0.0 and float(pitch.moment_b[0, 0]) > 0.0
    np.testing.assert_allclose(pitch.moment_b[0, 1:], 0.0, atol=1e-9)
    yaw = loads(steered, (0.0, 0.0, 80.0), cg=cg, fin_deflection=[0.0, a, 0.0, -a])
    assert float(yaw.force_b[0, 0]) < 0.0 and float(yaw.moment_b[0, 1]) > 0.0
    assert float(yaw.moment_b[0, 1]) == pytest.approx(float(pitch.moment_b[0, 0]), rel=1e-9)
    tail_first = loads(steered, (0.0, 0.0, -80.0), cg=cg, fin_deflection=[a, 0.0, -a, 0.0])
    assert float(tail_first.force_b[0, 1]) < 0.0, "in reversed flow the same deflection pushes the other way"


def test_deflections_must_match_the_fins(finned, steered):
    with pytest.raises(ValueError, match="4 fins are steerable"):
        loads(steered, (0.0, 0.0, 80.0), fin_deflection=[0.1] * 3)
    with pytest.raises(ValueError, match="0 fins are steerable"):
        loads(finned, (0.0, 0.0, 80.0), fin_deflection=[0.1] * 3)


def test_only_marked_fins_are_steered():
    """Canards that steer ahead of fixed tail fins."""
    g = model_rocket(count=3)
    canards = fin_set(2, 0.02, 0.01, 0.015, 0.01, 0.0125, ahead=0.25, control=FinControl())
    canards.name = "canards"
    g.fins = [canards, *g.fins]
    out = loads(build_aero(g), (0.0, 0.0, 80.0), cg=(0.0, 0.0, 0.15), fin_deflection=[0.05, -0.05])
    assert float(out.force_b[0, 1]) > 0.0 and float(out.moment_b[0, 0]) < 0.0, "canards push the nose"


# -- parameters, options, extras ---------------------------------------------------------------


def test_episode_parameters(finned):
    v, w, cg = (9.0, -4.0, 60.0), (0.7, 1.5, 3.0), (0.0, 0.0, 0.2)
    base = loads(finned, v, w, cg)
    still = loads(finned, v, (0.0, 0.0, 0.0), cg)

    axial = loads(finned, v, w, cg, params={"ca_scale": 1.3})
    np.testing.assert_allclose(axial.force_b[0, 2], 1.3 * base.force_b[0, 2], rtol=1e-12)
    np.testing.assert_allclose(axial.force_b[0, :2], base.force_b[0, :2], rtol=1e-12)

    normal = loads(finned, v, w, cg, params={"cn_scale": 0.8})
    np.testing.assert_allclose(normal.force_b[0, :2], 0.8 * base.force_b[0, :2], rtol=1e-12)
    np.testing.assert_allclose(normal.moment_b, 0.8 * base.moment_b, rtol=1e-9)
    np.testing.assert_allclose(normal.force_b[0, 2], base.force_b[0, 2], rtol=1e-12)

    shifted = loads(finned, v, w, cg, params={"cp_shift": 0.02})
    np.testing.assert_allclose(shifted.force_b, base.force_b, rtol=1e-12)
    np.testing.assert_allclose(shifted.moment_b[0], base.moment_b[0].numpy() + np.cross([0.0, 0.0, 0.02], [*base.force_b[0, :2], 0.0]), rtol=1e-9)
    assert float(shifted.aux["cp"] - base.aux["cp"]) == pytest.approx(0.02, rel=1e-6)

    undamped = loads(finned, v, w, cg, params={"damping_scale": 0.0})
    np.testing.assert_allclose(undamped.force_b, still.force_b, rtol=1e-12)
    np.testing.assert_allclose(undamped.moment_b, still.moment_b, rtol=1e-12)

    rolled = loads(finned, v, w, cg, params={"roll_moment_bias": 1e-3})
    torque = float(base.aux["dynamic_pressure"]) * finned.ref_area * finned.ref_length * 1e-3
    np.testing.assert_allclose(rolled.moment_b[0] - base.moment_b[0], [0.0, 0.0, torque], rtol=1e-6, atol=1e-12)


def test_testing_overrides():
    """``cp_override`` moves the static centre of pressure and leaves force and damping alone;
    ``cd_override`` replaces the whole axial build-up."""
    g = model_rocket()
    plain, forced = build_aero(g), build_aero(g, AeroOptions(cp_override=0.12, cd_override=0.5))
    alpha = np.radians([1.0, 10.0, 60.0])
    c = static_coefficients(forced, 0.3, alpha)
    np.testing.assert_allclose(c["z_cp"], 0.12, rtol=1e-4)
    np.testing.assert_allclose(c["cn"], static_coefficients(plain, 0.3, alpha)["cn"], rtol=1e-12)
    assert float(static_coefficients(forced, [0.1, 1.2], 0.0)["ca"][1]) == pytest.approx(0.5, rel=1e-6)
    damping = [loads(m, (0.0, 0.0, 60.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.2)).moment_b[0, 1]
               - loads(m, (0.0, 0.0, 60.0), (0.0, -1.0, 0.0), (0.0, 0.0, 0.2)).moment_b[0, 1] for m in (plain, forced)]
    assert damping[1] < 0.5 * damping[0] < 0.0


def test_centre_of_pressure_at_zero_incidence(finned):
    """Where the force vanishes the log and the quoted stability margin show the limit of the model that
    flies, with its override or its shift, not that of the plain one."""
    forced = build_aero(model_rocket(), AeroOptions(cp_override=0.3))
    assert float(static_coefficients(forced, 0.2, 0.0)["z_cp"]) == pytest.approx(0.3, rel=1e-6)
    straight = (0.0, 0.0, 60.0)
    at_rest, shifted = (float(loads(finned, straight, params={"cp_shift": s}).aux["cp"]) for s in (0.0, 0.02))
    assert shifted - at_rest == pytest.approx(0.02, rel=1e-6)


def test_quoted_slope_ignores_a_load_without_incidence():
    """A single canted fin pushes the rocket aside flying straight. That is no part of the slope or the
    stability margin, which are those of the same rocket without cant."""
    whole = model_rocket()
    plain, bent = model_rocket(), model_rocket()
    plain.fins = [replace(whole.fins[0], count=1, rotation=2.0 * np.pi * k / 3) for k in range(3)]
    bent.fins = [replace(plain.fins[0], cant=0.02), *plain.fins[1:]]
    a, b = (static_coefficients(build_aero(g), 0.3, 0.0) for g in (plain, bent))
    assert abs(float(b["cy"])) > 0.02
    for name in ("cn_alpha", "z_cp"):
        assert float(b[name]) == pytest.approx(float(a[name]), rel=0.01), name


def test_drag_off_the_axis_turns_the_rocket():
    """A lug at +x drags at +x: the force -z there gives a moment about +y."""
    g = rocket(0.1, 0.025, 0.3, items=[DragItem("lug", "protuberance", 0.2, 1e-4, 1.0, lateral=(0.015, 0.0))])
    out = loads(build_aero(g), (0.0, 0.0, 50.0), cg=(0.0, 0.0, 0.2))
    lug = 0.5 * 1.2 * 50.0**2 * 1e-4
    assert float(out.moment_b[0, 1]) == pytest.approx(0.015 * lug, rel=0.01)
    np.testing.assert_allclose(out.moment_b[0, [0, 2]], 0.0, atol=1e-9)


def test_airbrakes(finned):
    model = build_aero(model_rocket(), brake_area=2e-4)
    v = (0.0, 0.0, 50.0)
    half, stowed = loads(model, v, airbrake=[0.5]), loads(model, v, airbrake=[0.0])
    assert float(stowed.force_b[0, 2] - half.force_b[0, 2]) == pytest.approx(0.5 * 2e-4 * 0.5 * 1.2 * 50.0**2, rel=1e-6)
    assert float(loads(model, (0.0, 0.0, -50.0), airbrake=[1.0]).force_b[0, 2]) > 0.0
    with pytest.raises(ValueError, match="brake_area"):
        loads(finned, v, airbrake=[0.5])


def test_needs_a_body():
    with pytest.raises(ValueError, match="no body"):
        build_aero(VehicleGeometry([], [], [], 0.05, 1.0, 0.0))


# -- gradients ---------------------------------------------------------------------------------


@pytest.mark.parametrize("staged", [False, True])
def test_gradients_match_finite_differences(staged):
    """Through every branch: cant, deflection, lug, exhaust, brakes, episode parameters, the wake of
    fins ahead and the correction by a database with side force."""
    g = model_rocket(count=4, cant=0.02, control=FinControl())
    g.drag_items = [DragItem("lug", "protuberance", 0.2, 1e-5, 1.0, lateral=(0.015, 0.0))]
    database = None
    if staged:
        g.fins.append(fin_set(3, 0.03, 0.02, 0.02, 0.01, 0.0125, ahead=0.15, rotation=0.3))
        database = AeroDatabase(g.ref_area, g.ref_diameter, [AeroPoint(m, a, 0.8, 9.0 * a, 20.0 * a, cy=a, cs=2.0 * a, cl=0.01)
                                                             for m in (0.1, 1.0) for a in (0.05, 0.4, 2.0)])
    model = build_aero(g, database=database, brake_area=1e-4)
    v, w, cg = random_flight(5, seed=3)
    ep = EpisodeParams.nominal(5, dtype=F64).data

    def f(v, w, cg, density, params, deflection, brake):
        one = torch.ones(5, 1, dtype=F64)
        state = AirState(density, None, None, 340.0 * one, 1.8e-5 * one, None, None)
        out = model.loads(state, v, w, cg, EpisodeParams(params), exhaust_area=1e-4 * one, fin_deflection=deflection, airbrake=brake)
        return out.force_b / 100.0, out.moment_b / 10.0

    inputs = [x.clone().requires_grad_(True) for x in (v, w, cg, torch.full((5, 1), 1.2, dtype=F64), ep, 0.05 * torch.randn(5, 4, dtype=F64),
                                                       torch.full((5, 1), 0.3, dtype=F64))]
    assert torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("velocity", [(0.0, 0.0, 0.0), (0.0, 0.0, 50.0), (0.0, 0.0, -50.0), (30.0, 0.0, 0.0)])
def test_gradients_are_finite_at_special_points(finned, velocity):
    """At rest on the pad, at zero incidence, tail first and broadside."""
    v = torch.tensor([velocity], dtype=F64, requires_grad=True)
    w = torch.zeros(1, 3, dtype=F64, requires_grad=True)
    out = loads(finned, v, w, (0.0, 0.0, 0.2))
    total = out.force_b.sum() + out.moment_b.sum() + sum(a.sum() for a in out.aux.values())
    grads = torch.autograd.grad(total, (v, w))
    assert all(torch.isfinite(g).all() for g in grads)
    if not any(velocity):
        np.testing.assert_allclose(out.force_b.detach(), 0.0, atol=1e-9)
