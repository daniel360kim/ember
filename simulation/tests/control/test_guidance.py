"""Attitude references: where they point, and that their feed-forward rate is the rate of that motion."""

import math

import numpy as np
import pytest
import torch

from ember_sim.control.base import NavState
from ember_sim.control.guidance import AttitudeProfile, HoldLaunchAttitude, ReturnToPad, build_guidance, lean_direction
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.core.math3d import body_axis_w, quat_error, quat_exp, quat_from_two_vectors, quat_mul, quat_rotate, quat_rotate_inv, tilt_angle
from ember_sim.spec.control import AttitudeKnot, GuidanceSpec

F64 = torch.float64
SCHEDULE = [AttitudeKnot(time=1.0), AttitudeKnot(time=3.0, tilt_deg=8.0, azimuth_deg=350.0), AttitudeKnot(time=5.0, tilt_deg=8.0, azimuth_deg=20.0),
            AttitudeKnot(time=8.0, tilt_deg=30.0, azimuth_deg=20.0)]


def nav(time=0.0, rotvec=((0.1, -0.2, 2.5),), position=None, velocity=None, accel=None) -> NavState:
    """Time and rotation vectors set the batch size; everything else defaults to zero."""
    time = torch.as_tensor(time, dtype=F64).reshape(-1, 1)
    q = quat_exp(torch.as_tensor(rotvec, dtype=F64))
    b = max(len(time), len(q))
    full = lambda v: torch.zeros(b, 3, dtype=F64) if v is None else torch.as_tensor(v, dtype=F64).expand(b, 3)  # noqa: E731
    return NavState(time.expand(b, 1), q.expand(b, 4), full(None), full(accel), full(position)[:, 2:], full(velocity), full(position))


def heading(direction):
    """Tilt and compass azimuth in degrees of a direction (B, 3)."""
    e, n, u = direction.unbind(-1)
    return torch.rad2deg(torch.acos(u.clamp(-1, 1))), torch.rad2deg(torch.atan2(e, n)) % 360


LAUNCH = quat_exp(torch.tensor([[0.2, 0.1, 0.0]], dtype=F64))


@pytest.mark.parametrize("spec", [
    GuidanceSpec(), GuidanceSpec(type="launch_attitude"), GuidanceSpec(type="attitude_profile", profile=SCHEDULE), GuidanceSpec(type="return_to_pad")])
def test_the_error_is_a_pure_tilt_at_any_roll_angle(spec):
    """A gimbal cannot correct roll, and must not be told to."""
    n = nav(4.0, [[0.1, -0.2, 0.0], [0.3, 0.1, 2.0], [-0.5, 0.4, -3.0], [0.0, 0.0, 1.0]], position=[30.0, -40.0, 100.0], velocity=[3.0, 1.0, 30.0])
    ref = build_guidance(spec)(n, LAUNCH)
    np.testing.assert_allclose(ref.quat.norm(dim=-1), 1.0, atol=1e-12)
    error = quat_error(n.quat, ref.quat)
    np.testing.assert_allclose(error[:, 2], 0.0, atol=1e-12)
    # Turning through the error brings the nose onto the reference, by the shortest way.
    angle = 2 * torch.asin(error[:, :2].norm(dim=-1))
    np.testing.assert_allclose(torch.cos(angle), (body_axis_w(n.quat) * body_axis_w(ref.quat)).sum(-1), atol=1e-12)


def test_launch_attitude_keeps_the_direction_of_the_rail():
    ref = HoldLaunchAttitude()(nav(rotvec=[[0.0, 0.0, 1.0], [0.4, 0.0, -2.0]]), LAUNCH)
    np.testing.assert_allclose(body_axis_w(ref.quat), body_axis_w(LAUNCH).expand(2, 3), atol=1e-12)
    assert ref.omega.abs().max() == 0


def test_profile_passes_through_its_entries():
    """And between them stays between them, turns the short way through north, and holds both ends."""
    guide = AttitudeProfile(SCHEDULE)
    tilt, azimuth = heading(body_axis_w(guide(nav([0.0, 1.0, 3.0, 5.0, 8.0, 20.0]), LAUNCH).quat))
    np.testing.assert_allclose(tilt, [0, 0, 8, 8, 30, 30], atol=1e-5)
    np.testing.assert_allclose(azimuth[2:], [350, 20, 20, 20], atol=1e-5)
    tilt, azimuth = heading(body_axis_w(guide(nav(np.linspace(3.0, 5.0, 41)), LAUNCH).quat))
    assert float(tilt.min()) > 7.6 and float(tilt.max()) < 8.001
    assert np.all(np.diff((azimuth.numpy() + 180) % 360) > 0) and float(((azimuth + 180) % 360).max()) < 200.001
    tilt, _ = heading(body_axis_w(guide(nav(np.linspace(5.0, 8.0, 41)), LAUNCH).quat))
    assert np.all(np.diff(tilt.numpy()) > 0)


def test_flying_the_feed_forward_rate_follows_the_profile():
    """Integrate nothing but the reference rate, in body axes of a rocket that also rolls."""
    guide, dt = AttitudeProfile(SCHEDULE), 0.01
    n = nav(0.0, [[0.0, 0.0, 0.7]])
    q, roll, off = n.quat, torch.tensor([[0.0, 0.0, 0.8]], dtype=F64), []
    for k in range(round(9.0 / dt)):
        t = torch.full((1, 1), (k + 0.5) * dt, dtype=F64)
        middle = quat_mul(q, quat_exp(0.5 * dt * roll))
        rate = guide(NavState(t, middle, *[n.omega] * 2, n.altitude, n.velocity, n.position), LAUNCH).omega
        q = quat_mul(q, quat_exp(dt * (rate + roll)))
        if k % 100 == 0:
            ref = guide(NavState(t + 0.5 * dt, q, *[n.omega] * 2, n.altitude, n.velocity, n.position), LAUNCH)
            off.append(float(quat_error(q, ref.quat)[0, :2].norm()))
    assert max(off) < 5e-5
    assert math.degrees(float(tilt_angle(q))) == pytest.approx(30.0, abs=0.01)


def test_rate_starts_and_ends_at_rest_without_jumps():
    guide = AttitudeProfile(SCHEDULE)
    rate = guide(nav(np.linspace(0.0, 9.0, 9001)), LAUNCH).omega.norm(dim=-1).numpy()
    np.testing.assert_allclose(rate[[0, 1000, 8000, 9000]], 0.0, atol=1e-12)
    assert np.abs(np.diff(rate)).max() < 1e-3 and rate.max() < 0.3


def test_one_entry_is_a_constant_attitude():
    tilt, azimuth = heading(body_axis_w(AttitudeProfile([AttitudeKnot(time=2.0, tilt_deg=5, azimuth_deg=90)])(nav([0.0, 2.5, 9.0]), LAUNCH).quat))
    np.testing.assert_allclose(tilt, 5.0, atol=1e-6)
    np.testing.assert_allclose(azimuth, 90.0, atol=1e-6)


@pytest.mark.parametrize("profile, message", [([], "at least one"), ([AttitudeKnot(time=1), AttitudeKnot(time=1, tilt_deg=3)], "increase")])
def test_unusable_profiles_are_refused(profile, message):
    with pytest.raises(ValueError, match=message):
        AttitudeProfile(profile)


def test_return_to_pad_leans_toward_the_pad_up_to_its_limit():
    guide = ReturnToPad(0.01, 0.03, math.radians(8))
    lean = lambda **kw: body_axis_w(guide(nav(**kw), LAUNCH).quat)[0]  # noqa: E731
    np.testing.assert_allclose(lean(), [0, 0, 1], atol=1e-9)
    east = lean(position=[4.0, 0.0, 50.0])
    assert float(east[0]) == pytest.approx(-0.04, rel=0.05) and float(east[1]) == pytest.approx(0.0, abs=1e-9)
    assert float(lean(velocity=[0.0, 1.0, 50.0])[1]) == pytest.approx(-0.03, rel=0.05)
    far = heading(lean(position=[300.0, 400.0, 50.0])[None])
    assert 7.9 < float(far[0]) < 8.0 and float(far[1]) == pytest.approx(math.degrees(math.atan2(-3, -4)) % 360)
    np.testing.assert_allclose(body_axis_w(ReturnToPad(0.01, 0.03, 0.0)(nav(position=[9.0, 9.0, 9.0]), LAUNCH).quat), [[0, 0, 1]], atol=1e-9)


def test_return_to_pad_rate_is_that_of_its_reference():
    """Along a path with known velocity and acceleration, also where the limit bites."""
    guide, h = ReturnToPad(0.02, 0.05, math.radians(8)), 1e-4
    q = quat_exp(torch.tensor([[0.1, -0.05, 1.3]], dtype=F64))

    def at(t):
        t = torch.as_tensor([[t]], dtype=F64)
        path = lambda t: torch.cat([12 * torch.sin(t), 5 * t**2, 60 * t], dim=-1)  # noqa: E731
        d = 1e-3
        velocity = (path(t + d) - path(t - d)) / (2 * d)
        accel = (path(t + d) - 2 * path(t) + path(t - d)) / d**2 + torch.tensor([[0, 0, 9.81]], dtype=F64)
        return NavState(t, q, torch.zeros(1, 3, dtype=F64), quat_rotate_inv(q, accel), path(t)[:, 2:], velocity, path(t))

    for t in (0.05, 0.6, 2.0):
        before, now, after = (body_axis_w(guide(at(s), LAUNCH).quat) for s in (t - h, t, t + h))
        turn_w = torch.linalg.cross(now, (after - before) / (2 * h))
        torch.testing.assert_close(quat_rotate(q, guide(at(t), LAUNCH).omega), turn_w, atol=1e-5, rtol=0)


def test_return_to_pad_brings_the_rocket_back():
    """A point mass under 1.8 g of thrust along the reference, blown 5 m off the pad at 2 m/s."""
    guide = ReturnToPad(GuidanceSpec().position_gain, GuidanceSpec().velocity_gain, math.radians(8))
    p, v, up, dt = torch.tensor([[5.0, 0.0, 0.0]], dtype=F64), torch.tensor([[0.0, 2.0, 0.0]], dtype=F64), torch.tensor([[0.0, 0.0, 1.0]], dtype=F64), 0.02
    for _ in range(round(15 / dt)):
        nose = body_axis_w(guide(nav(position=p, velocity=v), LAUNCH).quat)
        v = v + dt * (1.8 * nose - up) * 9.81
        p = p + dt * v
    assert float(p[0, :2].norm()) < 0.3 and float(v[0, :2].norm()) < 0.2


def test_lean_vector_is_smooth_through_the_vertical():
    lean = torch.zeros(1, 2, dtype=F64, requires_grad=True)
    rate = torch.tensor([[0.3, -0.1]], dtype=F64)
    direction, turn = lean_direction(lean, rate)
    np.testing.assert_allclose(direction.detach(), [[0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(turn.detach(), [[0.1, 0.3, 0.0]], atol=1e-9)
    (direction.sum() + turn.sum()).backward()
    assert torch.isfinite(lean.grad).all()


def test_vertical_agrees_with_the_general_construction():
    n = nav(0.0, [[0.4, -0.3, 1.0], [0.0, 0.0, -2.0]])
    general = quat_mul(quat_from_two_vectors(body_axis_w(n.quat), torch.tensor([[0.0, 0.0, 1.0]] * 2, dtype=F64)), n.quat)
    np.testing.assert_allclose(quat_error(HoldVertical()(n, LAUNCH).quat, general)[:, :3], 0.0, atol=1e-12)
