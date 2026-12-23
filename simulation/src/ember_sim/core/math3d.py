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


def quat_identity(batch: int | None = None, *, device=None, dtype=None) -> Tensor:
    q = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtype)
    return q if batch is None else q.expand(batch, 4).clone()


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


def matrix_to_quat(m: Tensor) -> Tensor:
    """Inverse of :func:`quat_to_matrix` (Shepperd's method, branch by largest term)."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    tr = m00 + m11 + m22
    cand = torch.stack([m00, m11, m22, tr], dim=-1)
    # Four candidate (unnormalized) quaternions; each is well conditioned when its
    # own squared term is the largest.
    qx = torch.stack([1 + m00 - m11 - m22, m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] - m[..., 1, 2]], dim=-1)
    qy = torch.stack([m[..., 0, 1] + m[..., 1, 0], 1 - m00 + m11 - m22, m[..., 1, 2] + m[..., 2, 1], m[..., 0, 2] - m[..., 2, 0]], dim=-1)
    qz = torch.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m00 - m11 + m22, m[..., 1, 0] - m[..., 0, 1]], dim=-1)
    qw = torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + tr], dim=-1)
    allq = torch.stack([qx, qy, qz, qw], dim=-2)
    idx = cand.argmax(dim=-1)[..., None, None].expand(*cand.shape[:-1], 1, 4)
    q = torch.gather(allq, -2, idx).squeeze(-2)
    return quat_normalize(q)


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


def quat_to_euler(q: Tensor) -> Tensor:
    x, y, z, w = q.unbind(-1)
    ex = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    ey = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    ez = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return torch.stack([ex, ey, ez], dim=-1)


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


def solve3(m: Tensor, v: Tensor) -> Tensor:
    """Solve ``m x = v`` for (..., 3, 3) ``m`` and (..., 3) ``v``."""
    return matvec(inv3(m), v)


def matvec(m: Tensor, v: Tensor) -> Tensor:
    return torch.matmul(m, v.unsqueeze(-1)).squeeze(-1)


def parallel_axis(r: Tensor) -> Tensor:
    """Unit-mass parallel-axis tensor ``|r|^2 E - r r^T`` for offsets (..., 3)."""
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    return (r * r).sum(-1)[..., None, None] * eye - r.unsqueeze(-1) * r.unsqueeze(-2)
