"""How much a control loop can take before it goes unstable.

The loop is analysed the way it runs, as a sampled system that repeats from tick to tick. The rocket
with its servo, the sensors and the estimator are linearised by differentiating their own code, and
the controller by differences between nearby inputs, so compiled firmware and neural networks are
treated like a PID. Transport delay is a line of commands under way. For small motions the result is
exact, sampling included. It leaves out what has no slope: free play, deadband and resolution of
the servo, noise, and every limit.

Coefficients are frozen at the instant analysed, the roll rate is zero, and the velocity is held
unless ``drift`` is asked for. Drifting sideways changes the angle of attack over seconds, far slower
than the attitude loop. Rockets with fins get a slow unstable mode from it that matters little within a
burn but would spoil every verdict. The finless Atlas gets stable ones. With them its phase margin is
up to 4 degrees smaller, and so is gain reduction by up to 2 dB late in the burn, where it is scarce.

The loop is cut where the command enters the actuator chain. ``L`` is the transfer from there round
to the next command, with the sign reversed: the loop is stable as long as ``1 + L`` cannot vanish.
Channel 0 is rotation about body x, which ``dy`` steers, and channel 1 rotation about y, by ``-dx``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg
import torch
from torch import Tensor, nn

from ..core.math3d import quat_conj, quat_exp, quat_mul
from ..core.state import S
from ..spec.control import EstimatorSpec, GuidanceSpec
from .base import Controller, NavState, Reference
from .linearize import (
    ATTITUDE, AXIAL, DRIFT, SERVO, LinearModel, NominalFlight, batch_jacobian, delay_taps, displaced, linearize, reference_plant, rows, state_names, steered_window,
    vertical_flight,
)

if TYPE_CHECKING:
    from ..dynamics.plant import Plant
    from ..sim.loop import ClosedLoop, LoopMemory
    from ..sim.vehicle import Vehicle

_STEP = 1e-4            # difference step for the controller, in the SI unit of each of its inputs
_FASTEST = 1e-3         # what is left of a mode after one tick, below which it is delay and not dynamics
_LASTING = 0.999        # what is left of a mode after one tick, from which on it may never die out
_TINY = 1e-6            # relative size of a coupling that is rounding error; firmware and networks on board compute in single precision
_WARM_UP = 0.5          # s of flight that fill the memories of filters and policies
_RESPONSE = 2.0         # s, length of the step response
_TURN = np.array([[0.0, 1.0], [-1.0, 0.0]])  # nozzle command (dx, dy) to the channels described above

# What a controller sees, as one vector: attitude, rate, specific force, altitude, velocity and
# position, then attitude and rate of the reference.
_SEEN = [3, 3, 3, 1, 3, 3, 3, 3]
_REFERENCE_TILT = [16, 17]


def loop_analysis(vehicle: "Vehicle", controller: Controller, estimator: EstimatorSpec | None = None, time: float | None = None, *,
                  sweep: int = 25, drift: bool = False) -> dict[str, np.ndarray]:
    """Poles, frequency response, stability margins and step response of a control loop.

    Args:
        controller: designed for this vehicle; its ``dt`` is the control period.
        estimator: navigation filter; perfect knowledge when omitted.
        time: s since the launch command, rounded to a tick. When omitted, the worst instant of the
            sweep: the first unstable one, or else that with the smallest disc margin.
        sweep: number of instants over the burn for the ``sweep_...`` arrays.
        drift: let the rocket pick up sideways speed. Needed for a controller that reacts to it.

    Returns:
        Arrays by name. A margin that nothing limits is infinite, and in an unstable loop it is NaN.

        ================================= ========= =====================================================
        ``time``, ``stable``              ()        instant analysed; whether the closed loop is stable
        ``open_loop_poles``               (n, 2)    of ``L``: real and imaginary part, rad/s
        ``closed_loop_poles``             (n, 2)
        ``frequency``                     (F,)      rad/s, up to half the control rate
        ``gain_db``, ``phase_deg``        (F, 2)    of ``L``, by channel, while the other one is closed
        ``gain_margin_db``                ()        how much the loop gain may rise
        ``gain_reduction_db``             ()        how much it may fall; finite for an unstable rocket
        ``phase_margin_deg``              ()        smallest phase shift at unit gain that ends stability
        ``crossover``                     ()        rad/s, highest frequency of unit gain
        ``delay_margin``                  ()        s, how much longer the delay may get
        ``disc_margin``                   ()        0 to 2, see :func:`disc_margin`
        ``step_time``                     (T,)      s since the reference attitude jumped by one unit
        ``step_tilt``, ``step_nozzle``    (T, 2)    attitude and nozzle angle per unit of the jump, by channel
        ``sweep_time``, ``sweep_stable``, (sweep,)  every scalar above, over the burn
        ``sweep_gain_margin_db``, ...
        ================================= ========= =====================================================
    """
    from ..sim.assemble import build_loop

    loop = build_loop(vehicle, estimator=estimator or EstimatorSpec(), guidance=GuidanceSpec(), controller=controller, dt=controller.dt)
    times = np.linspace(*steered_window(vehicle), sweep)
    model = linearize_loop(vehicle, loop, times if time is None else np.append(times, time), drift=drift)
    trips = [model.round_trip(i) for i in range(len(model.time))]
    scalars = [{"time": float(t), **trip.scalars()} for t, trip in zip(model.time, trips)]
    chosen = sweep if time is not None else int(np.argmin([s["disc_margin"] if s["stable"] else -1.0 for s in scalars]))
    return {
        **{name: np.array(value) for name, value in scalars[chosen].items()}, **trips[chosen].plots(), **model.step_response(chosen),
        **{f"sweep_{name}": np.array([s[name] for s in scalars[:sweep]]) for name in scalars[0]},
    }


# --- the loop as a linear system ---------------------------------------------------------------------


@dataclass(frozen=True)
class LoopModel:
    """A control loop near N instants of the nominal flight, cut open at the command.

        x[k+1]  = a x[k] + b v[k] + e r[k]
        turn[k] = c x[k]          + d r[k]

    ``turn`` is the command the controller works out and ``v`` the one the actuator chain gets, both
    by channel. ``v = turn`` closes the loop. ``r`` is an attitude added to the reference, about body
    x and y.
    """

    time: np.ndarray            # (N,) s since the launch command
    dt: float                   # s, control period
    states: tuple[str, ...]     # names; those of the rocket are the names of linearize.LinearModel
    a: np.ndarray               # (N, n, n)
    b: np.ndarray               # (N, n, 2)
    c: np.ndarray               # (N, 2, n)
    d: np.ndarray               # (N, 2, 2)
    e: np.ndarray               # (N, n, 2)

    def round_trip(self, i: int) -> "RoundTrip":
        """The transfer from ``v`` round to ``turn`` at one instant."""
        kept = _without_idle(self.a[i], self.b[i])
        return RoundTrip(self.dt, kept.T @ self.a[i] @ kept, kept.T @ self.b[i], self.c[i] @ kept)

    def step_response(self, i: int) -> dict[str, np.ndarray]:
        closed, push = self.a[i] + self.b[i] @ self.c[i], self.e[i] + self.b[i] @ self.d[i]
        history = np.zeros((round(_RESPONSE / self.dt) + 1, *push.shape))
        for k in range(1, len(history)):
            history[k] = closed @ history[k - 1] + push
        tilt, nozzle = ([self.states.index(name) for name in names] for names in (ATTITUDE, (SERVO[1], SERVO[0])))
        return {
            "step_time": np.arange(len(history)) * self.dt,
            "step_tilt": history[:, tilt, [0, 1]], "step_nozzle": history[:, nozzle, [0, 1]] * [1.0, -1.0],
        }


def _without_idle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the states without the modes that last and that the input never moves.

    Only among the few modes that last is looked for idle ones. Which of all modes the input moves cannot be told: a policy that
    remembers its last observations hands them on from tick to tick, and after a dozen steps rounding errors look like something moved.
    """
    t, q, count = scipy.linalg.schur(a.T, output="real", sort=lambda real, imaginary: math.hypot(real, imaginary) > _LASTING)
    lasting = q[:, :count]      # lasting.T @ a = t[:count, :count].T @ lasting.T
    return _others(lasting @ _others(_reached(t[:count, :count].T, lasting.T @ b)))


def _others(basis: np.ndarray) -> np.ndarray:
    """Orthonormal basis of all that is at right angles to an orthonormal ``basis``."""
    return np.linalg.qr(basis, mode="complete")[0][:, basis.shape[1]:]


def _reached(a: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the smallest space that holds the columns of ``start`` and that ``a`` never leaves."""
    basis, block = np.empty((len(a), 0)), start
    size, growth = np.linalg.norm(start, 2), np.linalg.norm(a, 2)
    while block.shape[1]:
        for _ in range(2):  # once would leave rounding errors
            block = block - basis @ (basis.T @ block)
        u, s, _ = np.linalg.svd(block, full_matrices=False)
        new = u[:, s > _TINY * size]
        basis, block, size = np.hstack([basis, new]), a @ new, growth
    return basis


@dataclass(frozen=True)
class RoundTrip:
    """``-L`` as a system without idle modes, which last although the command does not move them.

    They do whatever they do, loop or no loop. An attitude estimate that integrates the gyro, for
    example, never loses the error it started with. That is no instability of the loop.
    """

    dt: float                   # s
    a: np.ndarray               # (n, n)
    b: np.ndarray               # (n, 2)
    c: np.ndarray               # (2, n)

    def poles(self) -> tuple[np.ndarray, np.ndarray]:
        """Of the open and of the closed loop: what is left of each mode after one tick."""
        return np.linalg.eigvals(self.a).astype(complex), np.linalg.eigvals(self.a + self.b @ self.c).astype(complex)

    def transfer(self, frequency: np.ndarray) -> np.ndarray:
        """``L`` (F, 2, 2) at frequencies in rad/s."""
        t, q = scipy.linalg.schur(self.a, output="complex")
        z = np.exp(1j * self.dt * np.asarray(frequency, float))
        b = q.conj().T @ self.b
        x = np.empty((len(z), *b.shape), complex)
        with np.errstate(divide="ignore", invalid="ignore"):  # infinite where a frequency hits a pole
            for k in range(len(t) - 1, -1, -1):
                x[:, k] = (b[k] + t[k, k + 1:] @ x[:, k + 1:]) / (z - t[k, k])[:, None]
            return -(self.c @ q) @ x

    def scalars(self) -> dict[str, float | bool]:
        """Stability and margins, named as in :func:`loop_analysis`."""
        opened, closed = self.poles()
        names = ("gain_margin_db", "gain_reduction_db", "phase_margin_deg", "crossover", "delay_margin", "disc_margin")
        if np.abs(closed).max() >= 1.0 - 1e-9:
            return {"stable": False, **dict.fromkeys(names, math.nan)}
        w = self._frequencies(np.concatenate([opened, closed]))
        loop = self.transfer(w)
        most, least, phase, crossover, delay = zip(*(margins(w, one_channel(loop, channel)) for channel in (0, 1)))
        values = _db(min(most)), -_db(max(least)), math.degrees(min(phase)), max(crossover), min(delay), disc_margin(loop)
        return {"stable": True, **dict(zip(names, map(float, values)))}

    def _frequencies(self, poles: np.ndarray) -> np.ndarray:
        """Dense enough to interpolate between, also around lightly damped poles."""
        top = math.pi / self.dt
        s = np.log(poles[np.abs(poles) > _FASTEST]) / self.dt
        sharp = s[(s.imag > 0) & (np.abs(s.real) < 0.1 * np.abs(s))]
        near = [p.imag + abs(p.real) * np.linspace(-8, 8, 65) for p in sharp]
        w = np.concatenate([[0.0, top], np.geomspace(1e-4, top, 600), *near])
        return np.unique(w[(w >= 0.0) & (w <= top)])

    def plots(self) -> dict[str, np.ndarray]:
        """Poles and frequency response, named as in :func:`loop_analysis`."""
        w = np.geomspace(0.1, math.pi / self.dt, 300)
        full = self.transfer(w)
        loop = np.stack([one_channel(full, channel) for channel in (0, 1)], axis=1)
        gain = _db(np.abs(loop))
        phase = np.degrees(np.unwrap(np.angle(loop), axis=0))
        # Choose the multiple of 360 degrees with which the phase at unit gain is -180 plus the margin.
        at = np.abs(gain).argmin(axis=0), [0, 1]
        phase += np.degrees(np.angle(-loop[at])) - 180.0 - phase[at]
        opened, closed = (self._per_second(z) for z in self.poles())
        return {"open_loop_poles": opened, "closed_loop_poles": closed, "frequency": w, "gain_db": gain, "phase_deg": phase}

    def _per_second(self, z: np.ndarray) -> np.ndarray:
        """(n, 2) real and imaginary parts, rad/s, the last mode to die out first."""
        s = np.log(z[np.abs(z) > _FASTEST]) / self.dt
        return np.stack([s.real, s.imag], axis=1)[np.lexsort((s.imag, -s.real))]


def linearize_loop(vehicle: "Vehicle", loop: "ClosedLoop", times: np.ndarray, *, drift: bool = False) -> LoopModel:
    """The model of ``loop`` steering ``vehicle`` near its nominal flight, at ``times`` rounded to ticks."""
    return surroundings(vehicle, loop, times, drift=drift).closed_by(loop.controller)


@dataclass(frozen=True)
class Surroundings:
    """All of a control loop but the controller, near N instants of the nominal flight: the rocket with its servo,
    sensors, estimator and guidance.

    Finding it takes much longer than closing the loop, so it is worth keeping while gains are tried.
    """

    flight: NominalFlight       # the instants
    rocket: LinearModel         # continuous, with its servo
    step: LinearModel           # the same over a tick, without the delay
    delay: float                # s, of the command
    names: tuple[str, ...]      # states of the plant
    navigation: list[np.ndarray]                        # see :func:`_navigation_slopes`
    seen: tuple[NavState, Reference]                    # what the controller sees when nothing is off
    before: list[tuple[NavState, Reference]]            # and what it has seen in the ticks before, oldest first

    def closed_by(self, controller: Controller) -> LoopModel:
        if not controller.numeric_memory:
            raise ValueError("what this controller remembers is a heap of bytes, which has no slope, so its loop cannot be analysed. "
                             "Of a policy on board analyse the policy itself, a controller of the type 'policy'")
        controller = _precise(controller)
        memory = controller.initial_memory(len(self.step.time), dtype=torch.float64)
        with torch.no_grad():
            for nav, ref in self.before:
                memory = controller(nav, ref, memory)[1]
        return _joined(self.step, self.delay, self.names, self.navigation, _controller_slopes(controller, *self.seen, memory))


def surroundings(vehicle: "Vehicle", loop: "ClosedLoop", times: np.ndarray, *, drift: bool = False) -> Surroundings:
    """What surrounds the controller of ``loop``, if it has one, at ``times`` rounded to ticks."""
    loop, plant = _precise(loop), reference_plant(vehicle)
    flight, memory, before = _along_nominal(vehicle, plant, loop, np.round(np.atleast_1d(times) / loop.dt).astype(int))
    rocket = linearize(plant, flight).without(AXIAL if drift else AXIAL + DRIFT)
    *navigation, nav, ref = _navigation_slopes(plant, loop, flight, memory)
    return Surroundings(flight, rocket, rocket.discrete(loop.dt), loop.chain.delay, state_names(plant), navigation, (nav, ref), before)


def _precise(module: nn.Module) -> Any:
    """The module in float64 on the CPU, where the analysis takes place."""
    tensors = [t for t in [*module.parameters(), *module.buffers()] if t.is_floating_point()]
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in tensors):
        return copy.deepcopy(module).to("cpu", torch.float64)
    return module


def _joined(rocket: LinearModel, delay: float, names: tuple[str, ...], navigation: list[np.ndarray], controller: tuple[np.ndarray, np.ndarray]) -> LoopModel:
    """Put the parts of the loop in a ring and cut it at the command.

    Args:
        rocket: step of the rocket over a tick, without the delay.
        names: states of the plant, the columns of ``navigation[0]``.
        navigation, controller: see :func:`_navigation_slopes` and :func:`_controller_slopes`.
    """
    rocket, taps = rocket.with_delay(delay), delay_taps(delay, rocket.dt)
    by_offset, by_held, by_memory = navigation
    by_seen, by_own = controller
    count, seen = len(rocket.time), sum(_SEEN)

    # One state vector: the rocket with the commands under way, what the servo was given during the
    # last tick, because the accelerometer feels it start, and the memories of navigation and controller.
    parts = [
        rocket.states, ("held_x", "held_y"), tuple(f"navigation_{i}" for i in range(by_memory.shape[2])), tuple(f"controller_{i}" for i in range(by_own.shape[2])),
    ]
    states = sum(parts, ())
    ends = np.cumsum([0, *map(len, parts)])
    body, held, filters, private = (slice(*pair) for pair in zip(ends, ends[1:]))
    a, b, e = (np.zeros((count, len(states), n)) for n in (len(states), 2, 2))
    a[:, body, body], b[:, body] = rocket.a, rocket.b
    b[:, held] = taps[0] * np.eye(2)
    a[:, held, body.stop - 2 * (len(taps) - 1):body.stop] = np.kron(taps[1:], np.eye(2))

    # What navigation makes of that state: what the controller sees, then its own next memory.
    look = np.zeros((count, by_offset.shape[1], len(states)))
    known = [i for i, name in enumerate(rocket.states) if name in names]
    look[:, :, known] = by_offset[:, :, [names.index(rocket.states[i]) for i in known]]
    look[:, :, held], look[:, :, filters] = by_held, by_memory
    a[:, filters] = look[:, seen:]
    # What the controller makes of it: the command, then its own next memory.
    act = by_seen @ look[:, :seen]
    act[:, :, private] += by_own
    a[:, private], e[:, private] = act[:, 2:], by_seen[:, 2:, _REFERENCE_TILT]
    return _connected(LoopModel(rocket.time, rocket.dt, states, a, b @ _TURN.T, _TURN @ act[:, :2], _TURN @ by_seen[:, :2, _REFERENCE_TILT], e))


def _connected(m: LoopModel) -> LoopModel:
    """The model without the parts of the navigation that the attitude loop does not run through, such as
    the altitude filter: states that nothing links to the command or the reference, and states that link
    to neither the next command nor the tilt."""
    links = np.any(m.a != 0.0, axis=0)
    moved = np.any(m.b != 0.0, axis=(0, 2)) | np.any(m.e != 0.0, axis=(0, 2))
    watched = np.any(m.c != 0.0, axis=(0, 1)) | np.isin(m.states, ATTITUDE)
    for _ in m.states:
        moved, watched = moved | links @ moved, watched | watched @ links
    i = np.flatnonzero(moved & watched)
    return replace(m, states=tuple(m.states[k] for k in i), a=m.a[:, i][:, :, i], b=m.b[:, i], c=m.c[:, :, i], e=m.e[:, i])


def _along_nominal(vehicle: "Vehicle", plant: "Plant", loop: "ClosedLoop", ticks: np.ndarray) -> tuple[NominalFlight, "LoopMemory", list[tuple[NavState, Reference]]]:
    """The rocket in its nominal flight when the given ticks begin, what sensors and estimator remember then, after
    half a second of flight, and what the controller has seen during that time."""
    flight = vertical_flight(vehicle, loop.dt * np.arange(ticks.max() + 1))
    before = np.maximum(ticks - np.arange(round(_WARM_UP / loop.dt), 0, -1)[:, None], 0)
    with torch.no_grad():
        out = plant.evaluate(flight.time, flight.state, flight.command, flight.ctx)
        # The nominal flight is off the pad from the start, but until it climbs the accelerometer feels the pad.
        standing = flight.state[:, S.VEL.stop - 1:S.VEL.stop] <= 0.0
        out = replace(out, specific_force_b=torch.where(standing, -out.air.gravity_w, out.specific_force_b))
        everything, seen = (flight.time, out, flight.state, flight.ctx), []
        memory = loop.initial_memory(*rows(everything, torch.as_tensor(before[0])))
        for now in torch.as_tensor(before):
            nav, ref, memory = loop.observe(*rows(everything, now), memory)
            seen.append((nav, ref))
    return rows(flight, torch.as_tensor(ticks)), memory, seen


def _navigation_slopes(plant: "Plant", loop: "ClosedLoop", flight: NominalFlight, memory: "LoopMemory"):
    """Derivatives (N, outputs, inputs) of what sensors, estimator and guidance do in a tick.

    The outputs are what the controller sees and the next memory of sensors and estimator. The first
    three results are by the offset of the rocket from its nominal state, by the nozzle command that
    the servo had during the last tick, and by the memory. The other two are what the controller sees
    when nothing is off.
    """
    t, x, u, ctx = flight.time, flight.state, flight.command, flight.ctx
    sensors = memory.sensors.shape[1]

    def look(offset: Tensor, held: Tensor, remembered: Tensor):
        state = displaced(x, offset)
        out = plant.evaluate(t, state, torch.cat([u[:, :2] + held, u[:, 2:]], dim=-1), ctx)
        nav, ref, after = loop.observe(t, out, state, ctx, replace(memory, sensors=remembered[:, :sensors], estimator=remembered[:, sensors:]))
        return nav, ref, torch.cat([after.sensors, after.estimator], dim=-1)

    nominal = torch.zeros_like(x[:, 1:]), torch.zeros_like(u[:, :2]), torch.cat([memory.sensors, memory.estimator], dim=-1)
    with torch.no_grad():
        nav, ref, _ = look(*nominal)

    def changes(*inputs: Tensor) -> Tensor:
        seen, wanted, after = look(*inputs)
        return torch.cat([_shift(seen, wanted, nav, ref), after], dim=-1)

    return (*(slope.numpy() for slope in batch_jacobian(changes, *nominal)), nav, ref)


def _controller_slopes(controller: Controller, nav: NavState, ref: Reference, memory: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives (N, outputs, inputs) of (nozzle command, next memory) by what the controller sees and by
    its memory. They are central differences, all taken in one large batch."""
    count, seen = memory.shape[0], sum(_SEEN)
    n = seen + memory.shape[1]
    nav, ref, memory = rows((nav, ref, memory), torch.arange(count).repeat_interleave(2 * n))
    step = _STEP * torch.eye(n, dtype=memory.dtype)
    step = torch.cat([step, -step]).repeat(count, 1)
    with torch.no_grad():
        command, after = controller(*_shifted(nav, ref, step[:, :seen]), memory + step[:, seen:])
    up, down = torch.cat([command[:, :2], after], dim=-1).unflatten(0, (count, 2, n)).unbind(1)
    slope = ((up - down).transpose(1, 2) / (2.0 * _STEP)).numpy()
    return slope[:, :, :seen], slope[:, :, seen:]


def _shifted(nav: NavState, ref: Reference, step: Tensor) -> tuple[NavState, Reference]:
    """What the controller sees after a small ``step`` (B, 22) in the order of ``_SEEN``."""
    turn, omega, accel, altitude, velocity, position, ref_turn, ref_omega = step.split(_SEEN, dim=-1)
    return NavState(
        nav.time, quat_mul(nav.quat, quat_exp(turn)), nav.omega + omega, nav.accel + accel, nav.altitude + altitude,
        nav.velocity + velocity, nav.position + position,
    ), Reference(quat_mul(ref.quat, quat_exp(ref_turn)), ref.omega + ref_omega)


def _shift(nav: NavState, ref: Reference, nav0: NavState, ref0: Reference) -> Tensor:
    """The step from ``nav0, ref0`` to ``nav, ref``; the inverse of :func:`_shifted` to first order."""
    turn = lambda q, q0: 2.0 * quat_mul(quat_conj(q0), q)[:, :3]  # noqa: E731
    return torch.cat([
        turn(nav.quat, nav0.quat), nav.omega - nav0.omega, nav.accel - nav0.accel, nav.altitude - nav0.altitude,
        nav.velocity - nav0.velocity, nav.position - nav0.position, turn(ref.quat, ref0.quat), ref.omega - ref0.omega,
    ], dim=-1)


# --- margins -------------------------------------------------------------------------------------------


def one_channel(loop: np.ndarray, channel: int) -> np.ndarray:
    """Transfer (F,) round one channel of ``L`` (F, 2, 2) while the other channel is closed."""
    i, j = channel, 1 - channel
    with np.errstate(invalid="ignore"):
        return loop[:, i, i] - loop[:, i, j] * loop[:, j, i] / (1.0 + loop[:, j, j])


def margins(frequency: np.ndarray, loop: np.ndarray) -> tuple[float, float, float, float, float]:
    """Classical margins of a stable feedback loop from samples of its transfer ``L``.

    Changing the gain moves a pole across the stability limit exactly where ``L`` is real and
    negative, so the nearest such points on either side of -1 bound the gain. This needs no
    assumption about how many poles are unstable without feedback.

    Args:
        frequency: (F,) rad/s, from zero up, dense. For a sampled loop up to half the sampling rate.
        loop: (F,) complex. The first value does not matter if the loop contains an integrator.

    Returns:
        Largest and smallest factor on the gain; smallest phase shift in rad, either way, at unit
        gain; highest frequency of unit gain in rad/s; smallest additional delay in s.
    """
    static, w, loop = loop[0], frequency[1:], loop[1:]
    k, f = _sign_changes(loop.imag)
    real = [*_between(loop.real, k, f)]
    if abs(static - loop[0]) < 0.01 * abs(loop[0]):  # not so with an integrator, where it is infinite
        real.append(static.real)
    if abs(loop[-1].imag) < 1e-9 * abs(loop[-1]):    # a sampled loop is real at half the sampling rate
        real.append(loop[-1].real)
    limits = [-1.0 / r for r in real if r < 0.0]
    most, least = min((x for x in limits if x > 1.0), default=math.inf), max((x for x in limits if x < 1.0), default=0.0)

    k, f = _sign_changes(np.log(np.abs(loop)))
    if not len(k):
        return most, least, math.inf, math.nan, math.inf
    crossover, lag = _between(w, k, f), np.angle(-_between(loop, k, f))
    return most, least, np.abs(lag).min(), crossover.max(), ((lag % (2.0 * math.pi)) / crossover).min()


def _sign_changes(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Samples after which ``y`` changes sign, and how far on to the next one it does, 0 to 1."""
    k = np.flatnonzero(np.diff(np.signbit(y)))
    return k, y[k] / (y[k] - y[k + 1])


def _between(y: np.ndarray, k: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (1.0 - f) * y[k] + f * y[k + 1]


def disc_margin(loop: np.ndarray) -> float:
    """Symmetric disc margin ``alpha`` of ``L`` (F, 2, 2), from 0 to 2, with errors in both channels at once.

    The loop stays stable when each channel is multiplied by its own complex factor
    ``(1 + d / 2) / (1 - d / 2)`` with ``|d| < alpha``. That covers any gain between
    ``(2 - alpha) / (2 + alpha)`` and its inverse, any phase up to ``2 atan(alpha / 2)``, and
    combinations of them, which the classical margins do not. Seiler, Packard and Gahinet, "An
    Introduction to Disk Margins", IEEE Control Systems Magazine 40(5), 2020.

    The largest singular value makes no use of the fact that the errors do not mix the channels, so
    the result is on the safe side, and exact when the channels do not interact.
    """
    loop = loop[np.isfinite(loop).all(axis=(1, 2))]
    m = np.linalg.inv(np.eye(2) + loop) - 0.5 * np.eye(2)
    # The largest singular value of a 2 x 2 matrix in closed form, ten times faster than by decomposition.
    squares, det = (np.abs(m) ** 2).sum(axis=(1, 2)), np.abs(m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0])
    return 1.0 / math.sqrt(0.5 * (squares + np.sqrt(np.maximum(squares**2 - 4.0 * det**2, 0.0))).max())


def _db(factor):
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(factor)
