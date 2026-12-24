r"""Run-time aerodynamic loads of a vehicle at any flow angle, batched and differentiable.

All geometry has been condensed into tables of Mach number by ``build``. One evaluation adds up

* the body's attached cross-flow load, which is linear in the cross-flow and its rate of change
  along the axis, so a few numbers carry it;
* the body's separated cross-flow drag, summed over strips;
* every fin, with the flow at its own aerodynamic centre, in the wash of the vortices that leave the body
  ahead of it and, if it stands behind other fins, of their wakes;
* the axial force, friction with ``V u`` and pressure with ``u |u|``;
* skin friction on a spinning body.

Because each piece sees the local velocity ``v + w x r``, pitch, yaw and roll damping, the
shift of the centre of pressure with incidence and the forcing by cant and control fins need
no coefficients of their own.

Notation. ``u`` is the axial velocity, positive nose first. The lateral velocity of the axis at
station z is ``a + z b`` with ``b = (w_y, -w_x)``; the matrix ``y = [a, b]`` (B, 2, 2) describes it.
Lateral loads come back the same way, ``[f, m]``, force and its first moment about the aft end,
both over ``-rho/2``. Working about the aft end keeps every station a constant; one shift at the
end moves the moment to the CG.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ..core.math3d import cross
from ..core.params import EpisodeParams
from ..core.types import AirState, Loads
from .correction import DatabaseCorrection
from .tables import FIN_CHANNELS, AeroTables

#: (m/s)^2 added under square roots: keeps gradients finite at rest.
_EPS = 1e-6
#: Width of the stall in sine of incidence. Wings and plates of aspect ratio 1 to 3 lose
#: their lift over about 5 degrees either side of the peak.
_STALL_WIDTH = 0.035


class _Flow(NamedTuple):
    """Flow state shared by all parts of the vehicle, each (B, 1)."""

    u: Tensor            # m/s, axial velocity
    speed: Tensor        # m/s
    cosine: Tensor       # of the angle of attack
    sound_speed: Tensor  # m/s
    log_re: Tensor       # log10 of the Reynolds number per metre


class _Uniform(nn.Module):
    """Linear interpolation on a uniform axis that starts at zero, clamped at the end.

    ``core.interp.Table1D`` does the same for any axis; this one saves a third of the calls.
    """

    def __init__(self, step: float, values):
        super().__init__()
        self.inverse, self.last = 1.0 / step, len(values) - 1.0 - 1e-4
        self.register_buffer("values", torch.as_tensor(values, dtype=torch.float64))

    def forward(self, q: Tensor) -> Tensor:
        """``q`` (B, 1) of non-negative numbers. Returns (B, C)."""
        at = (q * self.inverse).clamp_max(self.last)
        below = at.long().clamp_min(0)                  # NaN turns into a huge negative index
        i = below[:, 0]
        return torch.lerp(self.values[i], self.values[i + 1], at - below)


class AeroForces(nn.Module):
    """Level-0 aerodynamics, satisfying ``dynamics.interfaces.AeroModel``.

    Build it with :func:`ember_sim.aero.build_aero`.
    """

    def __init__(self, tables: AeroTables):
        super().__init__()
        t = self.tables = tables
        self.ref_area, self.ref_length = float(t.ref_area), float(t.ref_diameter)
        self.cp_override = t.cp_override
        self.correction: DatabaseCorrection | None = None
        self.drag_factor = 1.0                          # on all of the axial force, that of the correction included
        self.by_mach = _Uniform(t.mach[1] - t.mach[0], t.channels)
        self.by_crossflow_mach = _Uniform(t.crossflow_step, t.crossflow)
        self._cuts = t.channel_sizes
        nodes = len(t.log_re)
        self.re_start, self.re_inverse, self.re_last = float(t.log_re[0]), 1.0 / float(t.log_re[1] - t.log_re[0]), nodes - 1.0 - 1e-4
        self.separation_end, self.separation_inverse = float(t.separation[1]), 1.0 / float(t.separation[1] - t.separation[0])

        def buffer(name, value, dtype=torch.float64):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype))

        buffer("re_columns", [[k * nodes + side for side in (0, 1) for k in range(4)]], torch.long)
        buffer("base_filled", [[0.0, 1.0 / t.base_area, 1.0 / t.base_area] if t.base_area > 0 else [0.0] * 3])
        buffer("to_axis", [[-1.0, -1.0, 0.0]])
        buffer("turn", [[0.0, -1.0], [1.0, 0.0]])       # (x, y) @ turn = (y, -x)
        buffer("stations", torch.stack([torch.ones(len(t.strip_z), dtype=torch.float64), torch.as_tensor(t.strip_z)]))
        buffer("strip_area", t.strip_area.reshape(1, -1))
        buffer("strip_tilt", (t.strip_area * t.strip_tilt).reshape(1, -1))
        buffer("from_tail", t.strip_reach[:1] ** 2)
        buffer("from_nose", t.strip_reach[1:] ** 2)
        self.off_axis = bool(abs(t.channels[:, sum(self._cuts[:3]) - 2 : sum(self._cuts[:3])]).max() > 0)
        self.brake_area = t.brake_area
        self.fins, self.controls = t.fin_count, t.control_count
        self.canted = bool(self.fins and abs(t.fin_cant).max() > 0)
        self.wakes = t.wash is not None
        if self.fins:
            buffer("fin_normal", t.fin_normal)          # (2, F)
            buffer("fin_radial", t.fin_radial)          # (2, F), times the radius of the fin's centre
            buffer("fin_radius", t.fin_radius.reshape(-1, 1))
            buffer("fin_centroid", t.fin_centroid.reshape(1, -1))
            buffer("fin_cant", t.fin_cant.reshape(1, -1))
            buffer("of_set", t.of_set)                  # (S, F)
            buffer("vortex_wash", t.vortex_wash)        # (S, N)
            buffer("vortex_age", t.vortex_age)          # (S, N)
            if self.wakes:
                buffer("wake_reach", t.wake_reach)      # (F, F), fin ahead by fin behind
            buffer("mix_alike", t.mix_alike)            # (n, F): each set's mean deflection
            buffer("mix_differing", t.mix_differing)    # (n, F): what is left of each fin's own

    def loads(
        self,
        air: AirState,
        v_air_b: Tensor,
        omega_b: Tensor,
        cg_b: Tensor,
        ep: EpisodeParams,
        *,
        exhaust_area: Tensor,
        fin_deflection: Tensor | None = None,
        airbrake: Tensor | None = None,
    ) -> Loads:
        """Force and moment about the CG, body axes. See ``AeroModel`` for the arguments."""
        w = omega_b * ep.damping_scale
        to_axis = cg_b * self.to_axis                   # from the CG to the axis abeam of it
        v = v_air_b + cross(w, to_axis)
        u, zc = v[:, 2:3], cg_b[:, 2:3]
        v2 = (v * v).sum(-1, keepdim=True) + _EPS
        speed = torch.sqrt(v2)
        mach = speed / air.sound_speed
        flow = _Flow(u, speed, u / speed, air.sound_speed, torch.log10(air.density * speed / air.viscosity + 1.0))
        body, by_re, axial, fins, wash, cp0 = self.by_mach(mach).split(self._cuts, dim=-1)

        # Lateral loads: [f, m] over -rho/2, m about the aft end.
        across = v[:, :2]
        growth = w[:, :2] @ self.turn
        y = torch.stack([across - growth * zc, growth], dim=-1)
        lateral, roll, induced = self._lateral(flow, body, fins, wash, y, growth, w[:, 2:3], fin_deflection)
        f, m = lateral[..., 0], lateral[..., 1]
        if self.cp_override is not None:
            still = torch.zeros_like(growth)
            rigid = self._lateral(flow, body, fins, wash, torch.stack([across, still], dim=-1), still, still[:, :1], fin_deflection)[0]
            m = m - rigid[..., 1] + self.cp_override * rigid[..., 0]
        along, spin_drag = self._axial(flow, by_re, axial, exhaust_area, airbrake)

        half_rho, ca_scale = -0.5 * air.density, self.drag_factor * ep.ca_scale
        normal, drag = half_rho * ep.cn_scale, half_rho * ca_scale
        q_s = -half_rho * v2 * self.ref_area
        f, m = normal * f, normal * (m + (ep.cp_shift - zc) * f)   # m about the CG from here on
        f_z = drag * along
        m_z = q_s * self.ref_length * ep.roll_moment_bias + normal * speed * spin_drag * w[:, 2:3]
        if self.fins:
            m_z = m_z + normal * roll
            if induced is not None:
                f_z = f_z + normal * induced
        alpha = torch.atan2(torch.sqrt((across * across).sum(-1, keepdim=True) + _EPS), u)
        if self.correction is not None:
            df, dm, d_ca, d_cl = self.correction(mach, alpha, across / speed, zc - ep.cp_shift)
            f, m = f - q_s * ep.cn_scale * df, m - q_s * ep.cn_scale * dm
            f_z = f_z - q_s * ca_scale * d_ca
            m_z = m_z + q_s * self.ref_length * d_cl

        force = torch.cat([f, f_z], dim=-1)
        # A lateral force f at height h above the CG turns it by h z x f.
        bending = -(m @ self.turn)
        if self.off_axis:
            bending = bending + drag * axial[:, 3:] * (u * u.abs())
        moment = torch.cat([bending, m_z], dim=-1) + cross(to_axis, force)

        # For logs and margins. ``cp`` falls back to its small-angle limit as the force vanishes.
        per_q = 1.0 / (q_s + 1e-9)
        f2, small = (f * f).sum(-1, keepdim=True), (1e-3 * q_s) ** 2 + 1e-12
        cp = zc + ((m * f).sum(-1, keepdim=True) + small * (cp0 + ep.cp_shift - zc)) / (f2 + small)
        return Loads(force, moment, {
            "alpha": alpha, "mach": mach, "dynamic_pressure": q_s / self.ref_area,
            "cn": torch.sqrt(f2 + 1e-24) * per_q, "ca": -f_z * per_q, "cp": cp,
        })

    def _axial(self, flow: _Flow, by_re: Tensor, plain: Tensor, exhaust_area: Tensor, airbrake: Tensor | None) -> tuple[Tensor, Tensor]:
        """Axial force over ``-rho/2``, and what ``-rho/2 V`` times the spin rate multiplies to give
        the moment of skin friction, m^4.

        Friction goes with ``V u``. Base and pressure come as half the sum and half the difference
        of the nose-first and the tail-first drag area, so ``even u|u| + odd u^2`` picks the right
        one without a branch.
        """
        u = flow.u
        at = ((flow.log_re - self.re_start) * self.re_inverse).clamp(0.0, self.re_last)
        below = at.long().clamp_min(0)
        pick = by_re.gather(1, below + self.re_columns)
        areas, spin_drag = torch.lerp(pick[:, :4], pick[:, 4:], at - below).split([3, 1], dim=-1)
        # friction, even base, odd base; burning nozzles fill part of the base.
        areas = areas * (1.0 - exhaust_area * self.base_filled).clamp_min(0.0) + plain[:, :3]
        square = u * u.abs()
        total = (areas * torch.cat([flow.speed * u, square, u * u], dim=-1)).sum(-1, keepdim=True)
        if airbrake is not None:
            if self.brake_area is None:
                raise ValueError("airbrakes are deployed, but the aerodynamic model has no drag area for them; pass brake_area to build_aero")
            total = total + self.brake_area * airbrake * square
        return total, spin_drag

    def _lateral(self, flow: _Flow, body: Tensor, fins: Tensor, wash: Tensor, y: Tensor, growth: Tensor, spin: Tensor, deflection: Tensor | None):
        """``[f, m]`` of the whole vehicle, and the roll moment and axial force of the fins."""
        u = flow.u
        # Attached cross-flow on the body. The root is cos(alpha / 2) (Allen and Perkins).
        size = u.abs()
        attached = (body[:, :4] * size + body[:, 4:] * u).unflatten(-1, (2, 2))
        out = y @ attached * torch.sqrt(0.5 + 0.5 * size / flow.speed).unsqueeze(-1)

        # Separated cross-flow on strips. With laminar separation its drag is there where the air has moved far enough
        # across the body: the distance from the upstream end times the lateral over the axial velocity.
        side = y @ self.stations                                                 # (B, 2, N)
        side2 = (side * side).sum(1)
        turbulent, broadside, fresh, slow = self.by_crossflow_mach(
            torch.sqrt(side2.mean(1, keepdim=True) + _EPS) / flow.sound_speed).split(1, dim=-1)
        laminar = ((self.separation_end - flow.log_re) * self.separation_inverse).clamp(0.0, 1.0) * slow
        moved, passed = side2 * torch.where(u > 0.0, self.from_nose, self.from_tail), u * u
        moved = moved * moved
        built_up = moved / (moved + passed * passed + _EPS**2)
        weight = (1.0 - laminar) * turbulent * (self.strip_area + flow.cosine * self.strip_tilt)
        weight = weight + laminar * (broadside + fresh * (flow.cosine * flow.cosine)) * self.strip_area * built_up
        pull = side * (weight * torch.sqrt(side2 + _EPS)).unsqueeze(1)           # (B, 2, N)
        out = out + pull @ self.stations.T
        if not self.fins:
            return out, None, None
        loads, roll, induced = self._fins(flow, fins, wash, y, growth, spin, deflection, self._vortex_wash(u, side2, pull))
        return out + loads, roll, induced

    def _vortex_wash(self, u: Tensor, side2: Tensor, pull: Tensor) -> Tensor:
        """Normal velocity (B, F) that every fin loses to the vortices of the separated flow ahead of it, m/s.

        What drags the strips aside, ``pull`` (B, 2, N) at the square ``side2`` (B, N) of the lateral velocity, trails
        behind them as the momentum of a pair of vortices (``interference.body_vortex_wash``) and drifts away with
        the cross-flow. Such a pair belongs to slender flow. Like the upwash of the body it fades with the square of
        the cosine of the incidence, and in tail-first flight the fins are ahead of it.
        """
        ahead, side2 = u.clamp_min(0.0).unsqueeze(1), side2.unsqueeze(1)
        along = ahead * ahead
        near = self.vortex_wash * ahead * along / ((along + side2 * self.vortex_age + _EPS) * (along + side2 + _EPS))      # (B, S, N)
        return (pull @ near.transpose(1, 2) @ self.of_set * self.fin_normal).sum(1)

    def _fins(self, flow: _Flow, row: Tensor, wash: Tensor, y: Tensor, growth: Tensor, spin: Tensor, deflection: Tensor | None, lost: Tensor):
        """``[f, m]``, roll moment and axial force of all fins; the last is None for undeflected ones. ``lost`` (B, F) is what
        the vortices of the body take from their normal velocity."""
        u, cosine = flow.u, flow.cosine
        (slope, extra, held, held_z, z_meets, z_half, spin_radius, vortex, plate, stall, cant_gain, pitch_gain, canted) = row.unflatten(
            -1, (FIN_CHANNELS, self.fins)).unbind(1)
        # Attached lift acts at the aerodynamic centre, which moves to the other quarter of the
        # chord in tail-first flow; the fin meets the flow at the mirror point of its chord.
        meets = z_meets - cosine * z_half
        here, slant = (y.transpose(1, 2) @ self.fin_normal).unbind(1)
        across = here + slant * meets
        normal = across + across * extra * (cosine * cosine) + spin * spin_radius - lost
        incidence = None
        if self.canted:
            incidence = self.fin_cant
            normal = normal - u * canted
        if deflection is not None:
            if deflection.shape[-1] != self.controls:
                raise ValueError(f"got {deflection.shape[-1]} fin deflections, but {self.controls} fins are steerable")
            sine = torch.sin(deflection)
            alike, differing = sine @ self.mix_alike, sine @ self.mix_differing
            normal = normal - u * (cant_gain * alike + pitch_gain * differing)
            incidence = alike + differing if incidence is None else incidence + alike + differing
        along = u - growth @ self.fin_radial
        if self.wakes:
            normal = normal + self._wake_wash(flow, y[..., 0], wash, normal * (1.0 - self._stalled(normal, along, stall)[0]))
        # Past the stall a fin is a plate with C_N = C_N(90 deg) sin a (2 - sin a), which keeps 91
        # percent of its broadside force at 45 deg and joins the attached branch without a dip.
        stalled, steep, total = self._stalled(normal, along, stall)
        flying = 1.0 - stalled
        attached = flying * slope * along.abs() * normal
        separated = (flying * vortex * steep + stalled * plate * (2.0 * total - steep)) * normal
        # Attached lift carries over onto the body: ``held`` is 1 + that share, ``held_z`` its moment.
        force = attached * held + separated
        moment = attached * (2.0 * self.fin_centroid - meets + held_z) + separated * self.fin_centroid
        on_fin = attached + separated
        loads = torch.stack([force, moment], dim=1) @ self.fin_normal.T          # (B, 2, 2), rows f and m
        induced = None if incidence is None else -(on_fin * incidence).sum(-1, keepdim=True)
        return loads.transpose(1, 2), on_fin @ self.fin_radius, induced

    @staticmethod
    def _stalled(normal: Tensor, along: Tensor, stall: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Share of each fin's attached flow that is gone, its normal speed and its speed, m/s."""
        steep = normal.abs()
        total = torch.sqrt(normal * normal + along * along + _EPS)
        return torch.sigmoid((steep / total - stall) / _STALL_WIDTH), steep, total

    def _wake_wash(self, flow: _Flow, across: Tensor, wash: Tensor, lifting: Tensor) -> Tensor:
        """Change (B, F) of the normal velocity at fins behind others, m/s.

        ``across`` (B, 2) is the lateral velocity of the tail, ``lifting`` (B, F) the normal velocity
        of every fin as far as it carries attached lift. A wake leaves with the free stream, so it
        rises off the fins behind as the incidence grows. In tail-first flight it is blown away from
        them; that the other fins then stand in a wake is left out.
        """
        forward = flow.u.clamp_min(0.0) ** 2
        near = forward / (forward + (across * across).sum(-1, keepdim=True) * self.wake_reach.flatten() + _EPS)
        return (lifting.unsqueeze(1) @ (wash * near).unflatten(-1, (self.fins, self.fins))).squeeze(1)
