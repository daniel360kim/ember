"""Time-varying mass properties of airframe plus motors, with a swinging TVC mount.

Bodies: the fixed airframe, the moving part of the TVC mount, and for each motor its case
and its remaining propellant. Motors and the mount are treated as axisymmetric about the
motor axis ``n``, so each inertia tensor is ``It E + (Ia - It) n n^T`` and follows the
gimbal without a matrix sandwich.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from ..core.params import EpisodeParams
from ..core.types import MassState, PropulsionState
from ..geometry.model import MassItem


def gimbal_axis(angles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Columns of the mount rotation ``G = Rx(-dy) Ry(dx)`` for deflections (B, 2).

    ``G z`` tilts toward body +x for positive dx and toward +y for positive dy, the v1
    sign convention.
    """
    dx, dy = angles[:, 0:1], angles[:, 1:2]
    sx, cx, sy, cy = dx.sin(), dx.cos(), dy.sin(), dy.cos()
    zero = torch.zeros_like(sx)
    ex = torch.cat([cx, -sy * sx, -cy * sx], dim=-1)
    ey = torch.cat([zero, cy, -sy], dim=-1)
    ez = torch.cat([sx, sy * cx, cy * cx], dim=-1)
    return ex, ey, ez


def rotate_by(cols: tuple[Tensor, Tensor, Tensor], v: Tensor) -> Tensor:
    """Apply the (B, 3)-column rotation to constant or batched vectors (B|1, N, 3)."""
    ex, ey, ez = (c.unsqueeze(1) for c in cols)
    return v[..., 0:1] * ex + v[..., 1:2] * ey + v[..., 2:3] * ez


class MassModel(nn.Module):
    """Assembles :class:`MassState` every dynamics evaluation.

    Args:
        airframe: everything except motors, *including* the moving part of the mount.
        propulsion: the motor bank (static tensors of :class:`PropulsionModel`).
        pivot: gimbal pivot station, or None without TVC.
        mount: moving part of the mount at zero deflection (axisymmetric), or None.
    """

    def __init__(self, airframe: MassItem, propulsion, pivot: float | None = None, mount: MassItem | None = None):
        super().__init__()
        fixed = airframe
        if mount is not None and mount.mass > 0:
            # Split the moving mass out of the weighed airframe without changing the total.
            m = airframe.mass - mount.mass
            if m <= 0:
                raise ValueError("gimbal moving mass exceeds the airframe mass it is part of")
            cg = (airframe.mass * airframe.cg - mount.mass * mount.cg) / m
            d_f, d_m = cg - airframe.cg, mount.cg - airframe.cg
            pa = lambda d: d @ d * np.eye(3) - np.outer(d, d)  # noqa: E731
            inertia = airframe.inertia - mount.inertia - mount.mass * pa(d_m) - m * pa(d_f)
            if np.linalg.eigvalsh(inertia).min() <= 0:
                raise ValueError("gimbal moving mass is inconsistent with the airframe inertia")
            fixed = MassItem("airframe (fixed)", m, cg, inertia)
        self.has_mount = mount is not None and mount.mass > 0
        k = propulsion.count
        self.motors = k
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
        self.register_buffer("air_mass", t([[fixed.mass]]))
        self.register_buffer("air_cg", t([fixed.cg]))
        self.register_buffer("air_inertia", t([fixed.inertia]))
        self.register_buffer("pivot", t([[0.0, 0.0, pivot if pivot is not None else 0.0]]))
        mm = mount if self.has_mount else MassItem("none", 0.0, np.array([0.0, 0.0, pivot or 0.0]), np.zeros((3, 3)))
        self.register_buffer("mount_mass", t([[mm.mass]]))
        self.register_buffer("mount_cg", t([[mm.cg]]))
        self.register_buffer("mount_inertia", t([[[mm.inertia[0, 0], mm.inertia[2, 2]]]]))
        self.register_buffer("eye", torch.eye(3, dtype=torch.float64).unsqueeze(0))
        # Flags over [mount, cases, propellants]
        g = propulsion.gimbaled.detach().cpu().double().reshape(1, k, 1)
        self.register_buffer("swing", torch.cat([torch.ones(1, 1, 1, dtype=torch.float64), g, g], dim=1))
        self.p = propulsion

    def forward(self, prop: PropulsionState, nozzle: Tensor, ep: EpisodeParams) -> tuple[MassState, dict[str, Tensor]]:
        """``nozzle``: (B, 2) actual mount deflection. Also returns gimbaled-assembly data."""
        p, b = self.p, nozzle.shape[0]
        air_m = self.air_mass * ep.dry_mass_scale
        air_r = self.air_cg + ep.cg_offset
        s = ep.inertia_scale.sqrt()
        air_i = self.air_inertia * (s.unsqueeze(-1) * s.unsqueeze(-2)) * ep.dry_mass_scale.unsqueeze(-1)

        aft, axis = p.aft_b.unsqueeze(0), p.axis_b.unsqueeze(0)
        r_case = aft + p.case_cg[None, :, None] * axis
        r_prop = aft + prop.prop_cg_z.unsqueeze(-1) * axis
        r0 = torch.cat([self.mount_cg.expand(b, 1, 3), r_case.expand(b, -1, 3), r_prop.expand(b, -1, 3)], dim=1)
        ax0 = torch.cat([axis.new_tensor([[[0.0, 0.0, 1.0]]]), axis, axis], dim=1)
        cols = gimbal_axis(nozzle)
        piv = self.pivot.unsqueeze(1)
        r = r0 + self.swing * (piv + rotate_by(cols, r0 - piv) - r0)
        n = ax0 + self.swing * (rotate_by(cols, ax0) - ax0)
        m = torch.cat([self.mount_mass.expand(b, 1), p.case_mass.unsqueeze(0).expand(b, -1), prop.prop_mass], dim=1)
        it_ia = torch.cat([self.mount_inertia.expand(b, 1, 2), p.case_inertia.unsqueeze(0).expand(b, -1, 2), prop.prop_inertia], dim=1)

        mass = air_m + m.sum(1, keepdim=True)
        mr = m.unsqueeze(-1) * r
        cg = (air_m * air_r + mr.sum(1)) / mass
        d_air = air_r - cg
        d = r - cg.unsqueeze(1)
        pm = (m.unsqueeze(-1) * d).transpose(1, 2) @ d + air_m.unsqueeze(-1) * d_air.unsqueeze(-1) * d_air.unsqueeze(-2)
        dia = it_ia[..., 1] - it_ia[..., 0]
        nn_ = (dia.unsqueeze(-1) * n).transpose(1, 2) @ n
        tr = lambda a: a.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]  # noqa: E731
        inertia = air_i + (it_ia[..., 0].sum(1)[..., None, None] + tr(pm)) * self.eye - pm + nn_

        # Rates from propellant burn (gimbal motion enters through h_rel in the plant).
        k = self.motors
        mdot = -prop.mdot
        rp, np_ = r[:, 1 + k:], n[:, 1 + k:]
        rp_rate = prop.prop_cg_rate.unsqueeze(-1) * np_
        dp = d[:, 1 + k:]
        cg_rate = ((mdot.unsqueeze(-1) * dp) + prop.prop_mass.unsqueeze(-1) * rp_rate).sum(1) / mass
        # sum(m d) = 0, so the common -cg_rate term drops out of the cross terms.
        c1 = (mdot.unsqueeze(-1) * dp).transpose(1, 2) @ dp
        c2 = (prop.prop_mass.unsqueeze(-1) * rp_rate).transpose(1, 2) @ dp
        pm_rate = c1 + c2 + c2.transpose(1, 2)
        dr = prop.prop_inertia_rate
        nn_rate = ((dr[..., 1] - dr[..., 0]).unsqueeze(-1) * np_).transpose(1, 2) @ np_
        inertia_rate = (dr[..., 0].sum(1)[..., None, None] + tr(pm_rate)) * self.eye - pm_rate + nn_rate

        ms = MassState(mass=mass, cg=cg, cg_rate=cg_rate, inertia=inertia, inertia_rate=inertia_rate)
        ge = {"mass": m * self.swing.squeeze(-1), "r": r, "axis": n, "it_ia": it_ia, "cols": cols, "pivot": piv}
        return ms, ge
