r"""Six-degree-of-freedom equations of motion of a rocket with changing mass.

States are the position and velocity of the *instantaneous* centre of mass C, the attitude
and the body rates (``core.state``). Writing momentum balance for the open system "airframe
plus the propellant still inside" with the Reynolds transport theorem gives, for exhaust
leaving along the motor axis (Eke, *Dynamics of Variable Mass Systems*, NASA CR-1998-208246,
is the standard reference for the same result):

  m a_C       = F_aero + T + m g + F_flow
  I w_dot     = M_C - w x (I w + h) - h_dot - I_dot w - sum_k mdot_k [ L_k x (w x L_k) + J_k w ]
  F_flow      = -2 sum_k mdot_k w x L_k + 2 mdot c_dot

``L_k`` runs from C to nozzle exit k, ``J_k = diag(R^2/4, R^2/4, R^2/2)`` accounts for the
finite exit radius, ``c_dot`` is the drift of C through the airframe, and ``h`` is the angular
momentum of internal parts relative to the airframe (swinging motor, reaction wheel). The
last two terms of the moment equation are jet damping. Because C already includes the
displaced motor, gimbal deflection moves the CG and its reaction torque appears through
``h_dot``; no separate "tail wags dog" patch is needed, and momentum is conserved to
integrator precision (tests/dynamics/test_plant.py).

The one term left out is the start-up force ``d(mdot)/dt L``, about 0.05 N for the few
milliseconds of an F-class ignition transient.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..core.constants import P_SL
from ..core.math3d import cross, inv3, matvec, quat_deriv, quat_exp, quat_from_two_vectors, quat_mul, quat_rotate, quat_to_matrix
from ..core.state import S, StateLayout
from ..core.types import Loads, PlantOutput
from ..spec.simulation import PhysicsOptions
from .interfaces import NEVER, EpisodeContext, Kinematics, PlantModule
from .mass import MassModel, rotate_by


class ControlLayout:
    """Commands in ``u``: gimbal deflections (rad) first, then named extras."""

    GIMBAL = slice(0, 2)

    def __init__(self, **extra: int):
        self.extra: dict[str, slice] = {}
        n = 2
        for name, size in extra.items():
            self.extra[name] = slice(n, n + size)
            n += size
        self.dim = n

    def __contains__(self, name: str) -> bool:
        return name in self.extra

    def __getitem__(self, name: str) -> slice:
        return self.extra[name]


class LaunchGuide(nn.Module):
    """Rail (or, with zero length, a pad): motion along one direction only, no rotation.

    ``origin_w`` is where the vehicle's aft end stands before launch. The direction of each
    row is the nominal one turned by ``ep.launch_tilt``.
    """

    def __init__(self, direction_w, length: float, origin_w=(0.0, 0.0, 0.0), friction: float = 0.0):
        super().__init__()
        d = torch.as_tensor(direction_w, dtype=torch.float64)
        self.register_buffer("nominal", (d / d.norm()).reshape(1, 3))
        self.register_buffer("origin", torch.as_tensor(origin_w, dtype=torch.float64).reshape(1, 3))
        self.length = float(length)
        self.friction = float(friction)

    def direction(self, ep) -> Tensor:
        turn = torch.cat([ep.launch_tilt, torch.zeros_like(ep.launch_tilt[:, :1])], dim=-1)
        d = self.nominal + cross(turn, self.nominal.expand_as(turn))
        return d / d.norm(dim=-1, keepdim=True)

    def travel(self, pos_w: Tensor, cg: Tensor, ep) -> Tensor:
        """Distance the aft end has moved along the guide, (B, 1)."""
        return ((pos_w - self.origin) * self.direction(ep)).sum(-1, keepdim=True) - cg[:, 2:3]


class Plant(nn.Module):
    """``x_dot = f(t, x, u, ctx)`` for a batch of independent rockets.

    Args:
        environment, propulsion, aero: see ``dynamics.interfaces``.
        mass: :class:`MassModel` built from the same propulsion model.
        servo: gimbal actuator (``dynamics.actuators.GimbalServo``) or None for a fixed motor.
        modules: optional :class:`PlantModule` plug-ins.
    """

    def __init__(self, environment, propulsion, mass: MassModel, aero=None, servo=None, *,
                 guide: LaunchGuide | None = None, modules: tuple[PlantModule, ...] = (), options: PhysicsOptions | None = None):
        super().__init__()
        self.environment, self.propulsion, self.mass, self.aero = environment, propulsion, mass, aero
        self.servo, self.guide = servo, guide
        self.modules_ = nn.ModuleList(modules)
        self.options = options or PhysicsOptions()
        states, controls = {}, {}
        for mod in modules:
            states.update(mod.states)
            controls.update(mod.controls)
        self.layout = StateLayout(**states)
        self.controls = ControlLayout(**controls)
        for mod in modules:
            mod.bind(self.layout, self.controls)

    # -- helpers ---------------------------------------------------------------------

    def context(self, ep, *, ignite: bool = False) -> EpisodeContext:
        """Fresh context: motors unlit (or all lit at t=0), nothing deployed."""
        b, like = ep.batch, ep.data
        n_rec = max((getattr(m, "devices", 0) for m in self.modules_), default=0)
        never = lambda n: like.new_full((b, n), NEVER)  # noqa: E731
        return EpisodeContext(
            ep=ep,
            t_ignite=like.new_zeros(b, self.propulsion.count) if ignite else never(self.propulsion.count),
            on_rail=like.new_full((b, 1), 1.0 if self.guide is not None else 0.0),
            t_deploy=never(n_rec),
            fill_time=like.new_ones(b, n_rec),
        )

    def launch_state(self, ctx: EpisodeContext, roll: float = 0.0) -> Tensor:
        """At rest on the guide, aft end at its origin, nose along its direction."""
        ep = ctx.ep
        x = self.layout.zeros(ep.batch, device=ep.data.device, dtype=ep.data.dtype)
        if self.guide is None:
            return x
        d = self.guide.direction(ep)
        spin = quat_exp(d.new_tensor([[0.0, 0.0, roll]]).expand_as(d))
        up = d.new_tensor([[0.0, 0.0, 1.0]]).expand_as(d)
        quat = quat_mul(quat_from_two_vectors(up, d), spin)
        t = torch.zeros_like(x[:, :1])
        u = x.new_zeros(ep.batch, self.controls.dim)
        cg = self.evaluate(t, torch.cat([x[:, :3], quat, x[:, 7:]], dim=-1), u, ctx).mass.cg
        return torch.cat([self.guide.origin + quat_rotate(quat, cg), quat, x[:, 7:]], dim=-1)

    def forward(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> Tensor:
        return self.evaluate(t, x, u, ctx).xdot

    # -- physics ---------------------------------------------------------------------

    def evaluate(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> PlantOutput:
        opt, ep, p = self.options, ctx.ep, self.propulsion
        pos, quat, vel, omega = x[:, S.POS], x[:, S.QUAT], x[:, S.VEL], x[:, S.OMEGA]
        rot = quat_to_matrix(quat)
        rot_t = rot.transpose(-1, -2)
        air = self.environment.sample(t, pos, ep)
        prop = p.sample(t, ctx.t_ignite, air.pressure if opt.altitude_thrust else torch.full_like(air.pressure, P_SL), ep)

        # Mount deflection actually reached by the nozzle.
        if self.servo is not None:
            d_gim, d_rate = self.servo.rates(x[:, S.GIMBAL], x[:, S.GIMBAL_RATE], u[:, ControlLayout.GIMBAL], ep)
            nozzle = x[:, S.GIMBAL] * ep.gimbal_gain + ep.gimbal_bias
        else:
            d_gim = d_rate = torch.zeros_like(x[:, S.GIMBAL])
            nozzle = d_gim
        ms, ge = self.mass(prop, nozzle, ep)
        cg, k = ms.cg, p.count

        # Thrust of every motor, applied at its nozzle exit.
        swing = p.gimbaled[None, :, None]
        axis = ge["axis"][:, 1:1 + k]
        exit0 = p.aft_b.unsqueeze(0)
        r_exit = exit0 + swing * (ge["pivot"] + rotate_by(ge["cols"], exit0 - ge["pivot"]) - exit0)
        mis, off = ep.thrust_misalign, ep.thrust_offset
        lateral = torch.cat([mis, torch.zeros_like(mis[:, :1])], dim=-1).unsqueeze(1)
        direction = axis + lateral
        direction = direction / direction.norm(dim=-1, keepdim=True)
        arm = r_exit - cg.unsqueeze(1)
        f_k = prop.thrust.unsqueeze(-1) * direction
        arm_t = arm + torch.cat([off, torch.zeros_like(off[:, :1])], dim=-1).unsqueeze(1)
        thrust = Loads(f_k.sum(1), cross(arm_t, f_k).sum(1), {"nozzle": nozzle})

        h_rel, h_rel_dot = torch.zeros_like(pos), torch.zeros_like(pos)
        inertia_rate, cg_rate = ms.inertia_rate, ms.cg_rate
        if self.servo is not None and opt.gimbal_inertia:
            sw = self._swing(ge, cg, ms.mass, nozzle, d_gim * ep.gimbal_gain, d_rate * ep.gimbal_gain)
            h_rel, h_rel_dot, cg_rate = sw[0], sw[1], cg_rate + sw[3]
        # Airspeed of the airframe material at the CG station (C itself drifts by cg_rate).
        v_air_b = matvec(rot_t, vel - air.wind_w) - cg_rate
        if self.aero is not None and opt.aerodynamics:
            exhaust = (prop.burning * p.exit_radius**2).sum(1, keepdim=True) * torch.pi
            if not opt.power_on_base_drag:
                exhaust = torch.zeros_like(exhaust)
            fins = x[:, self.layout["fins"]] if "fins" in self.layout else None
            brake = x[:, self.layout["airbrake"]] if "airbrake" in self.layout else None
            aero = self.aero.loads(air, v_air_b, omega, cg, ep, exhaust_area=exhaust, fin_deflection=fins, airbrake=brake)
        else:
            aero = Loads(torch.zeros_like(pos), torch.zeros_like(pos))

        force, moment = thrust.force_b + aero.force_b, thrust.moment_b + aero.moment_b
        extra_dot: dict[str, Tensor] = {}
        aux: dict[str, Tensor] = {}
        if len(self.modules_):
            kin = Kinematics(t, x, u, rot, omega, v_air_b, air, ms, prop, thrust)
            for mod in self.modules_:
                out = mod.contribute(kin, ctx)
                if out.loads is not None:
                    force, moment = force + out.loads.force_b, moment + out.loads.moment_b
                if out.h_rel is not None:
                    h_rel = h_rel + out.h_rel
                if out.h_rel_dot is not None:
                    h_rel_dot = h_rel_dot + out.h_rel_dot
                extra_dot.update(out.xdot)
                aux.update(out.aux)

        # Exhaust and internal mass flow.
        if opt.mass_flow_forces:
            flow = -2.0 * cross(omega, (prop.mdot.unsqueeze(-1) * arm).sum(1)) + 2.0 * prop.mdot.sum(1, keepdim=True) * cg_rate
            force = force + flow
        rhs = moment - cross(omega, matvec(ms.inertia, omega) + h_rel) - h_rel_dot
        if self.servo is not None and opt.gimbal_inertia:
            rhs = rhs - matvec(sw[2], omega)
        if opt.jet_damping:
            om = omega.unsqueeze(1)
            r2 = (p.exit_radius**2).unsqueeze(0)
            jw = torch.stack([0.25 * r2, 0.25 * r2, 0.5 * r2], dim=-1) * om
            lwl = om * (arm * arm).sum(-1, keepdim=True) - arm * (arm * om).sum(-1, keepdim=True)
            rhs = rhs - matvec(inertia_rate, omega) - (prop.mdot.unsqueeze(-1) * (lwl + jw)).sum(1)
        omega_dot = matvec(inv3(ms.inertia), rhs)

        specific = force / ms.mass
        accel = matvec(rot, specific) + air.gravity_w - 2.0 * cross(self.environment.earth_rate_w.expand_as(vel), vel)

        if self.guide is not None:
            accel, omega_dot, specific = self._constrain(accel, omega_dot, pos, vel, rot_t, air, cg, ctx)

        parts = [vel, quat_deriv(quat, omega), accel, omega_dot, d_gim, d_rate]
        parts += [extra_dot[name] for name in self.layout.extra]
        return PlantOutput(
            xdot=torch.cat(parts, dim=-1), air=air, mass=ms, propulsion=prop, aero=aero, thrust=thrust,
            accel_w=accel, omega_dot=omega_dot, specific_force_b=specific, aux={"v_air_b": v_air_b, **aux},
        )

    @staticmethod
    def _swing(ge: dict, cg: Tensor, mass: Tensor, nozzle: Tensor, rate: Tensor, accel: Tensor):
        """Exact momentum of the swinging assembly, for mount rotation ``Rx(-dy) Ry(dx)``.

        Returns relative angular momentum about C, its body-frame rate, the inertia rate
        caused by the motion, and the CG velocity caused by the motion.
        """
        sy, cy = nozzle[:, 1].sin(), nozzle[:, 1].cos()
        rx, ry, ax, ay = rate[:, 0], rate[:, 1], accel[:, 0], accel[:, 1]
        w = torch.stack([-ry, rx * cy, -rx * sy], dim=-1).unsqueeze(1)
        al = torch.stack([-ay, ax * cy - rx * ry * sy, -ax * sy - rx * ry * cy], dim=-1).unsqueeze(1)
        m, r, n, it_ia = ge["mass"].unsqueeze(-1), ge["r"], ge["axis"], ge["it_ia"]
        on = (m > 0).to(m.dtype)
        rel, d = r - ge["pivot"], r - cg.unsqueeze(1)
        it, dia = it_ia[..., 0:1] * on, (it_ia[..., 1:2] - it_ia[..., 0:1]) * on
        w_, al_ = w.expand_as(rel), al.expand_as(rel)
        r_dot = cross(w_, rel)
        r_ddot = cross(al_, rel) + cross(w_, r_dot)
        n_dot, n_w = cross(w_, n), (n * w).sum(-1, keepdim=True)
        h = (it * w + dia * n * n_w + m * cross(d, r_dot)).sum(1)
        hd = (it * al + dia * (n * (n * al).sum(-1, keepdim=True) + n_dot * n_w) + m * cross(d, r_ddot)).sum(1)
        a = (m * r_dot).transpose(1, 2) @ d
        b = (dia * n_dot).transpose(1, 2) @ n
        p_dot = a + a.transpose(1, 2)
        eye = torch.eye(3, dtype=cg.dtype, device=cg.device)
        i_dot = p_dot.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye - p_dot + b + b.transpose(1, 2)
        return h, hd, i_dot, (m * r_dot).sum(1) / mass

    def _constrain(self, accel, omega_dot, pos, vel, rot_t, air, cg, ctx):
        """While guided: slide along the rail, never backwards off its foot, no rotation."""
        g = self.guide
        d = g.direction(ctx.ep)
        speed = (vel * d).sum(-1, keepdim=True)
        along = (accel * d).sum(-1, keepdim=True)
        if g.friction > 0:
            side = (accel - along * d).norm(dim=-1, keepdim=True)
            along = along - g.friction * side * speed.gt(1e-3)
        at_foot = (g.travel(pos, cg, ctx.ep) <= 1e-9) & (speed <= 1e-9)
        along = torch.where(at_foot, along.clamp_min(0.0), along)
        held = ctx.on_rail > 0.5
        a = torch.where(held, along * d, accel)
        wd = torch.where(held, torch.zeros_like(omega_dot), omega_dot)
        return a, wd, matvec(rot_t, a - air.gravity_w)
