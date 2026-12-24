"""Momentum balance of a rocket and the gas in it, written down body by body.

An independent reference for the equations of motion. Position, velocity and spin of every body
inside the rocket follow from kinematics; so do linear and angular momentum about a fixed point
of the launch site. By the Reynolds transport theorem their time derivative plus what leaves
through the nozzles equals the external force and moment. The derivative is taken by automatic
differentiation, so no term has to be thought of. Only component data is shared with the plant.

The gas is taken to be massless but not motionless: it carries ``mdot`` from where the propellant
disappears to the nozzle exit, along the motor axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.func import jvp

from ember_sim.core.constants import P_SL
from ember_sim.core.params import EpisodeParams

F64 = torch.float64
E = torch.eye(3, dtype=F64)


def cross(a: Tensor, b: Tensor) -> Tensor:
    return torch.linalg.cross(a, b, dim=-1)


def rate(f, *at_and_rates):
    """Total derivative of ``f`` along (value, rate) pairs."""
    return jvp(f, tuple(a for a, _ in at_and_rates), tuple(r for _, r in at_and_rates))[1]


def turn(rotation_vector: Tensor) -> Tensor:
    """Rotation matrix (3, 3)."""
    return torch.linalg.matrix_exp(torch.stack([cross(rotation_vector, e) for e in E], dim=-1))


@dataclass
class Motion:
    """The airframe at one instant: position (world), velocity (world) and spin (body) of its aft end."""

    t: Tensor
    origin: Tensor
    rot: Tensor
    velocity: Tensor
    omega: Tensor


class OpenSystem:
    """The rocket of ``plant`` with its nozzle following ``gimbal(t) = (dx, dy)``."""

    def __init__(self, plant, gimbal):
        self.p, self.m, self.gimbal = plant.propulsion, plant.mass, gimbal
        self.pivot = plant.mass.pivot[0]

    def _mount(self, t: Tensor) -> tuple[Tensor, Tensor]:
        """Rotation of the gimbal, and its angular velocity in body axes."""
        pose = lambda s: turn(-E[0] * self.gimbal(s)[1]) @ turn(E[1] * self.gimbal(s)[0])  # noqa: E731
        spin = rate(pose, (t, torch.ones_like(t))) @ pose(t).T
        return pose(t), torch.stack([spin[2, 1], spin[0, 2], spin[1, 0]])

    def _parts(self, t: Tensor):
        """Bodies (mass, place, velocity, inertia, spin) and gas streams (mdot, source, exit, exit velocity, J, spin).

        Everything in body axes, from the aft end, velocities relative to the airframe.
        """
        g, w = self._mount(t)
        rest, m, p = torch.zeros(3, dtype=F64), self.m, self.p
        round_ = lambda it_ia, n: it_ia[0] * E + (it_ia[1] - it_ia[0]) * torch.outer(n, n)  # noqa: E731
        ring = self.pivot + g @ (m.mount_cg[0, 0] - self.pivot)
        bodies = [(m.air_mass[0, 0], m.air_cg[0], rest, m.air_inertia[0], rest),
                  (m.mount_mass[0, 0], ring, cross(w, ring - self.pivot), g @ torch.diag(m.mount_inertia[0, 0][[0, 0, 1]]) @ g.T, w)]
        streams = []
        for k in range(p.count):
            swing, spin = (g, w) if p.gimbaled[k] > 0.5 else (E, rest)
            end, axis = self.pivot + swing @ (p.aft_b[k] - self.pivot), swing @ p.axis_b[k]

            def grain(s):
                state = p.sample(s.reshape(1, 1), torch.zeros(1, p.count, dtype=F64), torch.full((1, 1), P_SL, dtype=F64), EpisodeParams.nominal(1, dtype=F64))
                return torch.cat([torch.stack([state.prop_mass[0, k], state.prop_cg_z[0, k]]), state.prop_inertia[0, k]])

            (mass, height, *inertia), (loss, climb, *_) = grain(t), rate(grain, (t, torch.ones_like(t)))
            for body_mass, z, it_ia in ((p.case_mass[k], p.case_cg[k], p.case_inertia[k]), (mass, height, torch.stack(inertia))):
                place = end + z * axis
                bodies.append((body_mass, place, cross(spin, place - self.pivot), round_(it_ia, axis), spin))
            source = height + mass * climb / loss       # d(m z)/dt = loss * source
            disc = p.exit_radius[k] ** 2 / 4 * (E + torch.outer(axis, axis))
            streams.append((-loss, end + source * axis, end, cross(spin, end - self.pivot), disc, spin))
        return bodies, streams

    def mass(self, t: Tensor) -> Tensor:
        return sum(m for m, *_ in self._parts(t)[0])

    def centre(self, t: Tensor) -> Tensor:
        """Centre of mass, body axes from the aft end."""
        return sum(m * r for m, r, *_ in self._parts(t)[0]) / self.mass(t)

    def momentum(self, t, origin, rot, velocity, omega) -> Tensor:
        """(6,) linear and angular momentum about the origin of the world frame."""
        bodies, streams = self._parts(t)
        p, h = torch.zeros(3, dtype=F64), torch.zeros(3, dtype=F64)
        for m, r, v, inertia, spin in bodies:
            at, speed = origin + rot @ r, velocity + rot @ (cross(omega, r) + v)
            p, h = p + m * speed, h + m * cross(at, speed) + rot @ (inertia @ (omega + spin))
        for mdot, source, end, *_ in streams:
            a, b = origin + rot @ source, origin + rot @ end
            p, h = p + mdot * (b - a), h + mdot * cross(a, b)      # integral of r x dr along the stream is a x b
        return torch.cat([p, h])

    def outflow(self, s: Motion) -> Tensor:
        """(6,) momentum leaving per second because the nozzles themselves move; the rest is thrust."""
        out = torch.zeros(6, dtype=F64)
        for mdot, _, end, v, disc, spin in self._parts(s.t)[1]:
            at, speed = s.origin + s.rot @ end, s.velocity + s.rot @ (cross(s.omega, end) + v)
            out = out + mdot * torch.cat([speed, cross(at, speed) + s.rot @ (disc @ (s.omega + spin))])
        return out

    def accelerations(self, s: Motion, force_w: Tensor, moment_w: Tensor) -> tuple[Tensor, Tensor]:
        """Of the aft end (world) and of the spin (body), for external loads about the world origin, thrust included."""
        change = lambda accel: self.follow(self.momentum, s, (accel[:3], accel[3:]))  # noqa: E731
        still = change(torch.zeros(6, dtype=F64))
        response = torch.stack([change(e) - still for e in torch.eye(6, dtype=F64)], dim=-1)
        solution = torch.linalg.solve(response, torch.cat([force_w, moment_w]) - self.outflow(s) - still)
        return solution[:3], solution[3:]

    def follow(self, f, s: Motion, accel: tuple[Tensor, Tensor]):
        """Total derivative of ``f(t, origin, rot, velocity, omega)`` along the motion."""
        spin = torch.stack([cross(s.omega, e) for e in E], dim=-1)
        return rate(f, (s.t, torch.ones_like(s.t)), (s.origin, s.velocity), (s.rot, s.rot @ spin), (s.velocity, accel[0]), (s.omega, accel[1]))
