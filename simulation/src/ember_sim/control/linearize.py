"""Linear models of a rocket along its nominal flight, for designing and judging controllers.

The nominal flight is a climb with the nose held exactly up. An unstable rocket could not fly it
open loop, so the attitude is prescribed instead of integrated: at every instant the nozzle is
turned until it cancels all other moments, and only the motion of the centre of mass is
integrated. The equations of motion are linearised there by automatic differentiation of the
plant itself, so every effect the simulator knows is in the model.

Coordinates are deviations from the nominal flight. ``attitude`` is the rotation vector, in body
axes, from the nominal to the actual attitude. For small angles ``(attitude_x, attitude_y)`` is
the tilt vector that the firmware computes as ``2 q_x, 2 q_y``. ``position`` and ``velocity`` are
in the world frame, everything else in body axes. A command ``dx`` turns the rocket about body
``-y`` and ``dy`` about ``+x``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np
import scipy.integrate
import scipy.linalg
import torch
from torch import Tensor, nn

from ..core.math3d import cross, quat_exp, quat_mul
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..dynamics.interfaces import NEVER, EpisodeContext

if TYPE_CHECKING:
    from ..dynamics.plant import Plant
    from ..sim.vehicle import Vehicle
    from ..spec.vehicle import Gimbal

ATTITUDE = ("attitude_x", "attitude_y")
RATE = ("rate_x", "rate_y")
SERVO = ("gimbal_x", "gimbal_y", "gimbal_rate_x", "gimbal_rate_y")
INTEGRAL = ("integral_x", "integral_y")
DRIFT = ("position_x", "position_y", "velocity_x", "velocity_y")
AXIAL = ("position_z", "velocity_z", "attitude_z", "rate_z")

_GRID = 0.02            # s, largest step through which the nominal climb is integrated
_ITERATIONS = 40        # allowed for the nominal climb to settle; five to ten are enough
_NUDGE = 1e-3           # m/s, to find out how acceleration depends on velocity
_WEAK = 1.0             # rad/s^2 per rad; around this and below the nozzle cannot trim anything


# --- nominal flight ------------------------------------------------------------------------------


@dataclass
class NominalFlight:
    """The rocket climbing with its nose exactly up, at N instants."""

    time: Tensor            # (N, 1) s since the launch command
    state: Tensor           # (N, n) plant state, nozzle at its trim deflection
    command: Tensor         # (N, nu) plant input that holds this attitude
    ctx: EpisodeContext     # N rows, off the pad


def vertical_flight(vehicle: "Vehicle", times: Sequence[float] | np.ndarray) -> NominalFlight:
    """Climb of the nominal rocket from the ground with the nose held up, in the mean wind without
    turbulence, at the given times (s since the launch command).

    The velocities at all instants are found together by Newton's method on ``v' = a(t, v)``. That
    takes a handful of evaluations of the plant on one large batch instead of a thousand on a batch
    of one.

    The launch configuration is flown. Motors lit by anything but the launch or a timer stay cold.
    The work is done in float64 on the CPU whatever the vehicle was cast to.
    """
    plant = reference_plant(vehicle)
    wanted = np.atleast_1d(np.asarray(times, float))
    if wanted.ndim != 1 or not wanted.size or not np.all(wanted >= 0):
        raise ValueError("the nominal flight needs a list of times, in seconds from the launch command on")
    grid = np.union1d(np.linspace(0.0, wanted.max(), math.ceil(wanted.max() / _GRID) + 1), wanted)
    t = torch.as_tensor(grid)[:, None]
    ctx = _context(vehicle, plant, EpisodeParams.nominal(len(grid), dtype=t.dtype).replace(turbulence_scale=0.0))
    x, u = plant.layout.zeros(len(grid), dtype=t.dtype), t.new_zeros(len(grid), plant.controls.dim)
    with torch.no_grad():
        x[:, 2] = plant.evaluate(t, x, u, ctx).mass.cg[0, 2]
        foot = x[:1, S.POS]
        for _ in range(_ITERATIONS):
            accel, slope, creep, u = _held_upright(plant, t, x, u, ctx)
            velocity = torch.as_tensor(_solve_linear(grid, (accel - slope * x[:, S.VEL]).numpy(), slope.numpy()))
            climbed = scipy.integrate.cumulative_trapezoid((velocity + creep).numpy(), grid, axis=0, initial=0.0)
            change = max((velocity - x[:, S.VEL]).abs().max() / (1.0 + velocity.abs().max()), (u[:, :2] - x[:, S.GIMBAL]).abs().max())
            x = torch.cat([foot + torch.as_tensor(climbed), x[:, S.QUAT], velocity, x[:, S.OMEGA], u[:, :2], x[:, S.GIMBAL_RATE.start:]], dim=-1)
            if change < 1e-7:
                break
        else:
            raise RuntimeError(f"the nominal climb of {vehicle.spec.name!r} did not settle; is its drag or the wind out of proportion?")
    return rows(NominalFlight(t, x, u, ctx), torch.as_tensor(np.searchsorted(grid, wanted)))


def _held_upright(plant: "Plant", t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """What a rocket whose nose is held up does at every instant, as long as it has lifted off.

    Returns the acceleration, m/s^2, and its derivative with respect to velocity along each axis, 1/s,
    both with the nozzle in trim; the velocity of the centre of mass beyond that of the state, m/s,
    because it creeps through the airframe as propellant burns; and the trimmed plant input.
    """
    count = len(t)
    # A second copy of all rows, a little faster along every axis, shows how the air resists.
    faster = torch.zeros_like(x)
    faster[:, S.VEL] = _NUDGE
    twice = torch.arange(count).repeat(2)
    before = u[twice]
    out = plant.evaluate(t[twice], torch.cat([x, x + faster]), before, rows(ctx, twice))
    trim = _trimmed(plant, out, before)
    moved = (trim - before)[:, :2] * (plant.servo.travel if plant.servo is not None else 0.0)
    push = moved * out.thrust.force_b[:, 2:3] / out.mass.mass       # sideways, by the nozzle in its new place
    accel, resisted = (out.accel_w + torch.nn.functional.pad(push, (0, 1))).chunk(2)
    lifted = torch.cummax((accel[:, 2:] > 0).to(t.dtype), dim=0).values
    creep = out.xdot[:count, S.POS] - x[:, S.VEL]
    return lifted * accel, lifted * (resisted - accel) / _NUDGE, lifted * creep, trim[:count]


def _solve_linear(t: np.ndarray, rate: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """(N, k) solutions of ``v' = rate + slope v`` that start at zero, by the trapezoidal rule."""
    half, none = 0.5 * np.diff(t)[:, None], np.zeros((1, rate.shape[1]))
    diagonal, below = np.vstack([none + 1.0, 1.0 - half * slope[1:]]), np.vstack([-1.0 - half * slope[:-1], none])
    gained = np.vstack([none, half * (rate[1:] + rate[:-1])])
    bands = np.stack([diagonal, below])
    return np.stack([scipy.linalg.solve_banded((1, 0), bands[:, :, k], gained[:, k]) for k in range(rate.shape[1])], axis=1)


def reference_plant(vehicle: "Vehicle") -> "Plant":
    """The launch configuration in float64 on the CPU, where all design calculations are done."""
    plant = vehicle.plant
    like = plant.mass.air_mass
    return with_crossed_axes(plant if like.dtype == torch.float64 and like.device.type == "cpu" else copy.deepcopy(plant).to("cpu", torch.float64))


def with_crossed_axes(plant: "Plant") -> "Plant":
    """The plant itself, or for a polar mount a copy that tilts its motor toward x and y with two servos like the one that tilts it.

    Upright, a polar mount has no linear model: which way the motor would tilt next depends on where the mount happens to stand.
    A controller asks for deflections toward x and y whatever the mount is, so it is designed for this one. What it does not
    know is the time that the mount takes to turn, which only a flight shows.
    """
    if plant.servo is None or not plant.servo.polar:
        return plant
    from ..dynamics.actuators import GimbalServo

    crossed = copy.deepcopy(plant)
    crossed.servo = GimbalServo(plant.servo.spec).to(plant.servo.zero)
    for module in crossed.modules_:
        if getattr(module, "servo", None) is not None:      # an airframe that bends feels the motor swing
            module.servo = crossed.servo
    return crossed


def _context(vehicle: "Vehicle", plant: "Plant", ep: EpisodeParams) -> EpisodeContext:
    """Off the pad, with the motors lit that need nothing but time to pass."""
    ctx = plant.context(ep)
    lit = [
        mount.spec.ignition.delay if mount.spec.ignition.event in ("launch", "time") else NEVER
        for mount in vehicle.configurations[0].mounts for _ in range(mount.motors.start, mount.motors.stop)
    ]
    return ctx.replace(t_ignite=ep.data.new_tensor([lit]).expand(ep.batch, -1), on_rail=torch.zeros_like(ctx.on_rail))


def rows(value: Any, index: Any) -> Any:
    """Batch rows of anything made of tensors: a tensor, a dataclass, a dict or a tuple of them."""
    if isinstance(value, Tensor):
        return value[index]
    if isinstance(value, EpisodeParams):
        return value.index(index)
    if isinstance(value, dict):
        return {name: rows(v, index) for name, v in value.items()}
    if isinstance(value, tuple):
        return tuple(rows(v, index) for v in value)
    return replace(value, **{f.name: rows(getattr(value, f.name), index) for f in fields(value)})


def _trimmed(plant: "Plant", out: PlantOutput, u: Tensor) -> Tensor:
    """The command that cancels the pitch and yaw acceleration left without it, as far as there is thrust."""
    if plant.servo is None:
        return u
    lever = out.mass.cg[:, 2:3] - plant.mass.pivot[:, 2:3]
    gain = out.thrust.force_b[:, 2:3] * lever / out.mass.inertia.diagonal(dim1=1, dim2=2)[:, :2] * plant.servo.travel.flip(1)
    turn = torch.stack([u[:, 1], -u[:, 0]], dim=-1)
    turn = (gain * turn - out.omega_dot[:, :2]) * gain / (gain**2 + _WEAK**2)
    # Strictly within the stops. A nozzle at its stop obeys only one way, and its derivative there would be that of a stuck one.
    stop = (1.0 - 1e-9) * plant.servo.limit
    gimbal = torch.stack([-turn[:, 1], turn[:, 0]], dim=-1).clamp(-stop, stop)
    return torch.cat([gimbal, u[:, 2:]], dim=-1)


# --- linear model --------------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearModel:
    """The rocket near N instants of its nominal flight.

    Continuous, ``d/dt x = a x + b u``, or after :meth:`discrete` the step from one tick to the
    next, ``x[k+1] = a x[k] + b u[k]``. ``u`` is the plant input.
    """

    time: np.ndarray            # (N,) s since the launch command
    a: np.ndarray               # (N, n, n)
    b: np.ndarray               # (N, n, m)
    states: tuple[str, ...]     # names of the n states, such as "attitude_x"
    dt: float | None = None     # s, None while continuous

    def index(self, names: Sequence[str]) -> list[int]:
        return [self.states.index(name) for name in names]

    def keep(self, names: Sequence[str]) -> "LinearModel":
        """Only these states, in this order; the others stay at their nominal value."""
        i = self.index(names)
        return replace(self, a=self.a[:, i][:, :, i], b=self.b[:, i], states=tuple(names))

    def without(self, names: Sequence[str]) -> "LinearModel":
        return self.keep([name for name in self.states if name not in names])

    def at(self, times: Sequence[float] | np.ndarray) -> "LinearModel":
        """Linear interpolation between the instants, held beyond the ends."""
        times = np.atleast_1d(np.asarray(times, float))
        where = np.interp(times, self.time, np.arange(len(self.time)))
        i = where.astype(int)
        j, w = np.minimum(i + 1, len(self.time) - 1), (where - i)[:, None, None]
        return replace(self, time=times, a=(1 - w) * self.a[i] + w * self.a[j], b=(1 - w) * self.b[i] + w * self.b[j])

    # -- of the continuous model ---------------------------------------------------------------

    def with_instant_servo(self) -> "LinearModel":
        """The nozzle is where the command wants it. A resting nozzle at angle d under the command d
        neither moves nor pushes back, so its effect is that of both together."""
        b = self.b.copy()
        b[:, :, :2] += self.a[:, :, self.index(SERVO[:2])]
        return replace(self, b=b).without(SERVO)

    def authority(self) -> np.ndarray:
        """(N, 2) angular acceleration, rad/s^2, per radian of nozzle angle: about body x from
        ``dy``, and about body -y from ``dx``."""
        b = self.with_instant_servo().keep(RATE).b
        return np.stack([b[:, 0, 1], -b[:, 1, 0]], axis=1)

    def discrete(self, dt: float) -> "LinearModel":
        """Exact step over ``dt`` with the input held and the coefficients frozen."""
        n, m = self.b.shape[1:]
        block = np.zeros((len(self.time), n + m, n + m))
        block[:, :n, :n], block[:, :n, n:] = self.a * dt, self.b * dt
        step = scipy.linalg.expm(block)
        return replace(self, a=step[:, :n, :n], b=step[:, :n, n:], dt=dt)

    # -- of the discrete model -----------------------------------------------------------------

    def with_integral(self) -> "LinearModel":
        """Adds the integral of the tilt as a controller forms it, ``integral += dt * tilt`` every tick."""
        old = self.index(ATTITUDE)
        a, b = self._grown(2)
        n = len(self.states)
        a[:, [n, n + 1], old] = self.dt
        a[:, [n, n + 1], [n, n + 1]] = 1.0
        return replace(self, a=a, b=b, states=self.states + INTEGRAL)

    def with_delay(self, delay: float) -> "LinearModel":
        """The nozzle command arrives ``delay`` seconds late, and the plant has no other input.

        Adds the commands under way as states ``pending1_x, pending1_y, pending2_x, ...``, one to
        several ticks old.
        """
        taps = delay_taps(delay, self.dt)
        count, n = len(taps) - 1, len(self.states)
        a, b = self._grown(2 * count)
        a[:, :n, n:] = np.concatenate([weight * self.b[:, :, :2] for weight in taps[1:]] or [self.b[:, :, :0]], axis=2)
        b[:, :n, :2] *= taps[0]
        if count:
            b[:, [n, n + 1], [0, 1]] = 1.0
            a[:, n + 2:, n:-2] = np.eye(2 * count - 2)
        return replace(self, a=a, b=b[:, :, :2], states=self.states + pending(count))

    def _grown(self, extra: int) -> tuple[np.ndarray, np.ndarray]:
        return np.pad(self.a, ((0, 0), (0, extra), (0, extra))), np.pad(self.b, ((0, 0), (0, extra), (0, 0)))


def pending(count: int) -> tuple[str, ...]:
    """Names of the commands under way, newest first."""
    return tuple(f"pending{age}_{axis}" for age in range(1, count + 1) for axis in "xy")


def delay_taps(delay: float, dt: float) -> np.ndarray:
    """Weights of the present and past commands in what the servo receives during one tick.

    The rule of ``sim.loop.ActuatorChain``: a delay of ``(n + f) dt`` holds the average of the
    commands n and n + 1 ticks old, weighted ``1 - f`` and ``f``.
    """
    ticks = delay / dt
    whole = math.floor(ticks + 1e-9)
    part = max(ticks - whole, 0.0)
    return np.array([0.0] * whole + ([1.0 - part, part] if part > 1e-9 else [1.0]))


def linearize(plant: "Plant", flight: NominalFlight) -> LinearModel:
    """Derivatives of the equations of motion at every instant of ``flight``, all in one batch."""
    x, u, omega = flight.state, flight.command, flight.state[:, S.OMEGA]

    def rates(offset: Tensor, control: Tensor) -> Tensor:
        xdot = plant(flight.time, displaced(x, offset), u + control, flight.ctx)
        turn = offset[:, 9:12] - cross(omega, offset[:, 3:6])  # exact to first order
        return torch.cat([xdot[:, S.POS], turn, xdot[:, S.VEL.start:]], dim=-1)

    a, b = batch_jacobian(rates, torch.zeros_like(x[:, 1:]), torch.zeros_like(u))
    return LinearModel(flight.time[:, 0].numpy(), a.numpy(), b.numpy(), state_names(plant))


def displaced(state: Tensor, offset: Tensor) -> Tensor:
    """The state a small step ``offset`` (B, n - 1) away, in the coordinates of :class:`LinearModel`."""
    quat = quat_mul(state[:, S.QUAT], quat_exp(offset[:, 3:6]))
    return torch.cat([state[:, S.POS] + offset[:, :3], quat, state[:, S.VEL.start:] + offset[:, 6:]], dim=-1)


def state_names(plant: "Plant") -> tuple[str, ...]:
    """Names of all states of a :class:`LinearModel` of this plant, in the order of the plant's state."""
    axes = {"position": "xyz", "attitude": "xyz", "velocity": "xyz", "rate": "xyz", "gimbal": "xy", "gimbal_rate": "xy"}
    axes.update({name: "".join(map(str, range(s.stop - s.start))) for name, s in plant.layout.extra.items()})
    return tuple(f"{name}_{axis}" for name, suffixes in axes.items() for axis in suffixes)


def batch_jacobian(f: Callable[..., Tensor], *at: Tensor) -> tuple[Tensor, ...]:
    """Derivatives (B, n_out, n_in) with respect to each argument of a function of batches whose rows
    do not depend on each other."""
    with torch.enable_grad():
        at = tuple(a.detach().requires_grad_(True) for a in at)
        out = f(*at)
        batch, n = out.shape
        seeds = torch.eye(n, dtype=out.dtype, device=out.device)[:, None].expand(n, batch, n)
        columns = torch.autograd.grad(out, at, seeds, is_grads_batched=True, allow_unused=True)
    return tuple(out.new_zeros(batch, n, a.shape[1]) if c is None else c.transpose(0, 1) for a, c in zip(at, columns))


# --- the burn --------------------------------------------------------------------------------------


def burn_model(vehicle: "Vehicle", knots: int) -> LinearModel:
    """Linear models, with all states, at evenly spaced instants while the gimbaled motor pushes."""
    model = linearize(reference_plant(vehicle), vertical_flight(vehicle, np.linspace(*steered_window(vehicle), knots)))
    if model.authority().min() <= 0.0:
        raise ValueError(f"the gimbal of {vehicle.spec.name!r} pivots above the centre of mass, so its nozzle turns the rocket the wrong way; "
                         "check the station of the pivot and the masses of the vehicle")
    return model


def steered_window(vehicle: "Vehicle") -> tuple[float, float]:
    """Interval, s since the launch command, in which the gimbaled motor delivers all but the first and
    the last percent of its impulse. Outside it there is hardly anything to steer with."""
    require_gimbal(vehicle)
    mount = next(m for m in vehicle.configurations[0].mounts if m.spec.gimbal is not None)
    ignition, motor = mount.spec.ignition, mount.motor
    if ignition.event not in ("launch", "time"):
        raise ValueError(f"the gimbaled motor {mount.spec.name!r} is lit by {ignition.event!r}; "
                         "a controller can only be designed for one that burns from launch or from a set time")
    spent = scipy.integrate.cumulative_trapezoid(motor.thrust, motor.time, initial=0.0)
    first, last = np.interp([0.01 * spent[-1], 0.99 * spent[-1]], spent, motor.time).tolist()
    return ignition.delay + first, ignition.delay + last


def nozzle_delay(vehicle: "Vehicle") -> float:
    """Seconds from reading the sensors until the servo has the command, as in ``sim.loop.ActuatorChain``."""
    return vehicle.spec.avionics.compute_delay + require_gimbal(vehicle).command_delay


def require_gimbal(vehicle: "Vehicle") -> "Gimbal":
    if vehicle.gimbal is None:
        raise ValueError(f"{vehicle.spec.name!r} has no thrust vectoring at launch, so there is nothing to steer with; "
                         "give one of its motors a gimbal or use the controller type 'none'")
    return vehicle.gimbal


class ServoObserver(nn.Module):
    """Where the nozzle is, worked out from the commands sent to it.

    Model servos report nothing back, so a controller that wants the deflection has to run a copy
    of the servo: transport delay, lag, and limits on angle and rate, all nominal. An acceleration
    limit is not modelled.

    The memory holds the states ``SERVO`` and the commands under way, in the order of :func:`pending`.
    """

    def __init__(self, model: LinearModel, gimbal: "Gimbal", *, dt: float, delay: float):
        """
        Args:
            model: continuous linear model of the vehicle, with its servo states.
            delay: s from reading the sensors until the servo has the command.
        """
        super().__init__()
        self.limit = math.radians(gimbal.limit_deg)
        # A servo follows a ramp at its rate limit with this error, and no larger one makes it faster.
        lag = gimbal.time_constant * (1.0 if gimbal.model == "first_order" else 2.0 * gimbal.damping_ratio)
        self.reach = lag * math.radians(gimbal.rate_limit_deg_s) if gimbal.rate_limit_deg_s else math.inf
        servo, taps = model.keep(SERVO), delay_taps(delay, dt)
        self.states = SERVO + pending(len(taps) - 1)
        self.memory_size = len(self.states)
        # Pulled by a constant error instead of toward an angle, which is how it slews at the limit.
        slewing = replace(servo, a=servo.a + np.pad(servo.b[:, :, :2], ((0, 0), (0, 0), (0, 2))))
        for name, m in (("", servo.discrete(dt)), ("slewing_", slewing.discrete(dt))):
            self.register_buffer(name + "step", torch.as_tensor(m.a[0].T.copy()))
            self.register_buffer(name + "drive", torch.as_tensor(m.b[0, :, :2].T.copy()))
        self.register_buffer("taps", torch.as_tensor(taps).reshape(-1, 1))

    def forward(self, command: Tensor, memory: Tensor) -> Tensor:
        """Memory one tick later, after ``command`` (B, 2) was sent."""
        servo, waiting = memory[:, :4], memory[:, 4:]
        sent = torch.cat([command.clamp(-self.limit, self.limit), waiting], dim=-1)
        arriving = (sent.unflatten(-1, (-1, 2)) * self.taps).sum(1)
        after = servo @ self.step + arriving @ self.drive
        if math.isfinite(self.reach):
            error = arriving - servo[:, :2]
            slewing = servo @ self.slewing_step + error.clamp(-self.reach, self.reach) @ self.slewing_drive
            after = torch.where((error.abs() > self.reach).repeat(1, 2), slewing, after)
        return torch.cat([after, sent[:, : waiting.shape[1]]], dim=-1)
