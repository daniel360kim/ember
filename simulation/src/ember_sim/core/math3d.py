"""Rotation math, batch-first and dtype/device agnostic.

Conventions (shared by the whole package, see docs/architecture.md):
  * Quaternions are scalar-LAST ``[x, y, z, w]`` and rotate body -> world.
  * Angular velocity is expressed in the BODY frame.
  * Every function is out-of-place and safe to backpropagate through.
"""

from __future__ import annotations

import torch
from torch import Tensor

_EPS = 1e-12


def cross(a: Tensor, b: Tensor) -> Tensor:
    return torch.linalg.cross(a, b, dim=-1)


def dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(dim=-1, keepdim=True)


def safe_norm(v: Tensor, eps: float = _EPS) -> Tensor:
    """``|v|`` with keepdim, and a finite (zero) gradient at ``v == 0``."""
    return torch.sqrt((v * v).sum(dim=-1, keepdim=True) + eps * eps)


def quat_normalize(q: Tensor) -> Tensor:
    return q / q.norm(dim=-1, keepdim=True)


def quat_conj(q: Tensor) -> Tensor:
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    v = aw * bv + bw * av + cross(av, bv)
    w = aw * bw - dot(av, bv)
    return torch.cat([v, w], dim=-1)


def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    """Rotate body vector ``v`` into the world frame."""
    qv, qw = q[..., :3], q[..., 3:]
    t = 2.0 * cross(qv, v)
    return v + qw * t + cross(qv, t)


def quat_rotate_inv(q: Tensor, v: Tensor) -> Tensor:
    """Rotate world vector ``v`` into the body frame."""
    qv, qw = q[..., :3], q[..., 3:]
    t = 2.0 * cross(qv, v)
    return v - qw * t + cross(qv, t)


def quat_to_matrix(q: Tensor) -> Tensor:
    """Rotation matrix (..., 3, 3) taking body vectors to world vectors."""
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = torch.stack(
        [
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ],
        dim=-1,
    )
    return m.unflatten(-1, (3, 3))


def quat_deriv(q: Tensor, omega_b: Tensor) -> Tensor:
    """Kinematics ``q_dot = 0.5 q * [omega, 0]`` for body-frame ``omega_b``."""
    qv, qw = q[..., :3], q[..., 3:]
    return 0.5 * torch.cat([qw * omega_b + cross(qv, omega_b), -dot(qv, omega_b)], dim=-1)


def quat_exp(rotvec: Tensor) -> Tensor:
    """Quaternion for a rotation vector (axis * angle), smooth through zero."""
    half = 0.5 * safe_norm(rotvec, 1e-9)
    return torch.cat([0.5 * rotvec * torch.sinc(half / torch.pi), torch.cos(half)], dim=-1)


def quat_log(q: Tensor) -> Tensor:
    """Rotation vector of the shortest rotation represented by ``q``."""
    q = torch.where(q[..., 3:] < 0, -q, q)
    n = safe_norm(q[..., :3], 1e-9)
    angle = 2.0 * torch.atan2(n, q[..., 3:])
    return q[..., :3] * (angle / n)


def quat_error(q: Tensor, q_ref: Tensor) -> Tensor:
    """Body-frame shortest rotation taking the vehicle from ``q`` to ``q_ref``.

    Same quantity v1's policies consume: ``q^-1 * q_ref`` with ``w >= 0``. For small
    errors ``2 * err[..., :3]`` is the body-frame rotation vector still to be flown.
    """
    e = quat_mul(quat_conj(q), q_ref)
    return torch.where(e[..., 3:] < 0, -e, e)


def quat_from_euler(euler: Tensor) -> Tensor:
    """Euler angles about X, Y, Z in radians (extrinsic x-y-z / ZYX) -> quaternion."""
    hx, hy, hz = (0.5 * euler).unbind(-1)
    cx, sx, cy, sy, cz, sz = hx.cos(), hx.sin(), hy.cos(), hy.sin(), hz.cos(), hz.sin()
    return torch.stack(
        [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        dim=-1,
    )


def body_axis_w(q: Tensor) -> Tensor:
    """World-frame direction of the body +Z (nose) axis."""
    x, y, z, w = q.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)


def tilt_angle(q: Tensor) -> Tensor:
    """Angle between body +Z and world up, radians (..., 1). Smooth at zero tilt."""
    s = torch.sqrt(q[..., 0:1] ** 2 + q[..., 1:2] ** 2 + _EPS)
    c = torch.sqrt(q[..., 2:3] ** 2 + q[..., 3:4] ** 2 + _EPS)
    return 2.0 * torch.atan2(s, c)


def quat_from_two_vectors(a: Tensor, b: Tensor) -> Tensor:
    """Shortest rotation taking direction ``a`` to direction ``b`` (antiparallel handled)."""
    a = a / safe_norm(a)
    b = b / safe_norm(b)
    w = 1.0 + dot(a, b)
    xyz = cross(a, b)
    helper = torch.where(a[..., 0:1].abs() < 0.9, a.new_tensor([1.0, 0.0, 0.0]), a.new_tensor([0.0, 1.0, 0.0]))
    flip = torch.cat([cross(a, helper.expand_as(a)), torch.zeros_like(w)], dim=-1)
    q = torch.where(w < 1e-7, flip, torch.cat([xyz, w], dim=-1))
    return quat_normalize(q)


def inv3(m: Tensor) -> Tensor:
    """Closed-form inverse of a (..., 3, 3) matrix. Fast for tiny batches, works on MPS."""
    a, b, c = m[..., 0, :], m[..., 1, :], m[..., 2, :]
    r0, r1, r2 = cross(b, c), cross(c, a), cross(a, b)
    det = (a * r0).sum(-1)[..., None, None]
    return torch.stack([r0, r1, r2], dim=-1) / det


def matvec(m: Tensor, v: Tensor) -> Tensor:
    return torch.matmul(m, v.unsqueeze(-1)).squeeze(-1)
