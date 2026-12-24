"""Rotations against scipy's, and gradients where a formula divides zero by zero."""

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from ember_sim.core import math3d as m

F64 = torch.float64


@pytest.fixture
def turns():
    return Rotation.random(200, rng=0)


def quat(r: Rotation) -> torch.Tensor:
    return torch.as_tensor(r.as_quat())     # scalar-last, like ours


def test_rotations_agree_with_scipy(turns):
    other, v = Rotation.random(200, rng=1), torch.as_tensor(np.random.default_rng(2).normal(size=(200, 3)))
    q, p = quat(turns), quat(other)
    same = lambda ours, theirs: np.testing.assert_allclose(ours.numpy(), theirs, atol=1e-14)  # noqa: E731
    same(m.quat_to_matrix(q), turns.as_matrix())
    same(m.quat_rotate(q, v), turns.apply(v.numpy()))
    same(m.quat_rotate_inv(q, v), turns.inv().apply(v.numpy()))
    same(m.quat_to_matrix(m.quat_mul(q, p)), (turns * other).as_matrix())
    same(m.quat_to_matrix(m.quat_conj(q)), turns.inv().as_matrix())
    same(m.body_axis_w(q), turns.apply([0.0, 0.0, 1.0]))
    same(m.quat_log(q), turns.as_rotvec())
    same(m.quat_to_matrix(m.quat_exp(torch.as_tensor(turns.as_rotvec()))), turns.as_matrix())
    np.testing.assert_allclose(m.tilt_angle(q)[:, 0], np.arccos(turns.as_matrix()[:, 2, 2]), atol=1e-7)


def test_euler_angles_turn_about_the_fixed_axes_in_order():
    angles = np.random.default_rng(3).uniform(-3, 3, (50, 3))
    np.testing.assert_allclose(m.quat_to_matrix(m.quat_from_euler(torch.as_tensor(angles))), Rotation.from_euler("xyz", angles).as_matrix(), atol=1e-14)


def test_the_error_is_the_shortest_way_in_body_axes(turns):
    """The way left to fly, as seen from the rocket, never more than half a turn, whichever sign the quaternions have."""
    small = Rotation.from_rotvec(np.random.default_rng(4).normal(scale=0.05, size=(200, 3)))
    e = m.quat_error(-quat(turns), quat(turns * small))
    assert (e[:, 3] > 0).all()
    np.testing.assert_allclose(m.quat_log(e), small.as_rotvec(), atol=1e-14)


def test_the_kinematics_integrate_to_a_constant_turn():
    """q' = q (omega, 0) / 2 with a constant body rate leads to q exp(omega t)."""
    q, omega, h = quat(Rotation.random(rng=5)).reshape(1, 4), torch.tensor([[0.4, -1.1, 0.7]], dtype=F64), 1e-3
    end = q
    for _ in range(1000):
        middle = end + 0.5 * h * m.quat_deriv(end, omega)
        end = end + h * m.quat_deriv(middle, omega)
    torch.testing.assert_close(end, m.quat_mul(q, m.quat_exp(omega)), atol=1e-6, rtol=0.0)


def test_the_shortest_turn_between_two_directions():
    a, b = (torch.as_tensor(np.random.default_rng(s).normal(size=(100, 3))) for s in (6, 7))
    q, unit = m.quat_from_two_vectors(a, b), lambda v: v / v.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(m.quat_rotate(q, unit(a)), unit(b), atol=1e-12, rtol=0.0)
    turned = 2.0 * torch.acos(q[:, 3].clamp(-1, 1))
    torch.testing.assert_close(turned, torch.acos((unit(a) * unit(b)).sum(-1)), atol=1e-7, rtol=0.0)
    for axis in torch.eye(3, dtype=F64):        # half a turn has no shortest way; any will do
        torch.testing.assert_close(m.quat_rotate(m.quat_from_two_vectors(axis[None], -axis[None]), axis[None]), -axis[None], atol=1e-12, rtol=0.0)


def test_inverse_of_a_matrix():
    a = torch.as_tensor(np.random.default_rng(8).normal(size=(50, 3, 3)))
    np.testing.assert_allclose(m.inv3(a), np.linalg.inv(a.numpy()), rtol=1e-9, atol=1e-9)
    v = torch.as_tensor(np.random.default_rng(9).normal(size=(50, 3)))
    np.testing.assert_allclose(m.matvec(a, v), np.einsum("nij,nj->ni", a, v), atol=1e-13)


UPRIGHT = [0.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("function, at", [
    (m.safe_norm, [0.0, 0.0, 0.0]), (m.quat_exp, [0.0, 0.0, 0.0]), (m.quat_log, UPRIGHT), (m.tilt_angle, UPRIGHT),
    (lambda q: m.quat_error(q, torch.tensor([UPRIGHT], dtype=F64)), UPRIGHT),
    (lambda v: m.quat_from_two_vectors(torch.tensor([[0.0, 0.0, 1.0]], dtype=F64), v), [0.0, 0.0, 1.0]),
], ids=["norm", "exp", "log", "tilt", "error", "two vectors"])
def test_gradients_are_finite_where_nothing_turns(function, at):
    """An upright, motionless rocket is where every flight begins."""
    x = torch.tensor([at], dtype=F64, requires_grad=True)
    for out in function(x).reshape(-1):
        slope, = torch.autograd.grad(out, x, retain_graph=True)
        assert torch.isfinite(slope).all()


def test_gradients_of_exp_and_log_agree_with_differences():
    small = torch.tensor([[1e-5, -2e-5, 3e-5], [0.3, -0.2, 0.9]], dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(m.quat_exp, small) and torch.autograd.gradcheck(lambda v: m.quat_log(m.quat_exp(v)), small[1:])
    slope = torch.autograd.functional.jacobian(lambda v: m.quat_log(m.quat_exp(v)), small[:1].detach())
    torch.testing.assert_close(slope[0, :, 0], torch.eye(3, dtype=F64), atol=1e-6, rtol=0.0)


def test_single_precision_keeps_small_angles():
    """A thousandth of a degree must survive, or the attitude filter would stand still."""
    angle = math.radians(1e-3)
    q = m.quat_exp(torch.tensor([[angle, 0.0, 0.0]], dtype=torch.float32))
    assert float(m.quat_log(q)[0, 0]) == pytest.approx(angle, rel=1e-6)
    assert float(m.tilt_angle(q)) == pytest.approx(angle, rel=1e-2)
