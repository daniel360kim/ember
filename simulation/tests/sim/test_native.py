"""The driver in native code against closed forms, and whole flights against the path that takes every step in Python."""

import math
import shutil
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe
from torch import Tensor, nn

from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.compiled import CompiledPlant, native_threads_only
from ember_sim.dynamics.interfaces import EpisodeContext
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.sim import native
from ember_sim.sim.adaptive import RK4, Event, integrate, next_tick
from ember_sim.sim.native import FOR_PYTHON, MARKED, QUIET, TICK, NativeLeg, NativeLegs

F32, F64 = torch.float32, torch.float64
G = 9.81

pytestmark = pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="needs a C++ compiler")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("native")


# --- the driver: a ball in a vacuum, watched by waves ---------------------------------------------------------------


@dataclass
class Carried:
    """What the integrator carries along. The driver wants the first two first."""

    u: Tensor
    plant: EpisodeContext
    passed: Tensor      # (B, 3) bool, which of the marks lie behind
    ticks: Tensor       # (B, 1) how many there have been
    noise: Tensor       # (B, 1) sum of the random numbers so far
    calls: Tensor       # (B, 1) how often Python has been called by a tick


class Waves(nn.Module):
    """Laws of which every consequence is known: the event functions are sines of the time or jump at a stop, and the stops are given."""

    DIRECTIONS, LAST = (1, -1, 0, 1), 3       # of the crossings that count; the last wave ends the flight

    def __init__(self, waves, marks, period, dtype):
        super().__init__()
        self.register_buffer("waves", torch.as_tensor(waves, dtype=dtype))      # rad/s, rad and level of each
        self.register_buffer("marks", torch.as_tensor(marks, dtype=dtype))      # s
        self.period = period

    def events(self, kind):
        wave = lambda t, x, ctx, k: torch.sin(self.waves[k, 0] * t + self.waves[k, 1]) - self.waves[k, 2]  # noqa: E731
        passed = lambda t, x, ctx, k: ctx.passed[:, k:k + 1].to(t.dtype) - 0.5  # noqa: E731
        return [*(Event(f"wave {k}", partial(wave, k=k), way, terminal=k == self.LAST) for k, way in enumerate(self.DIRECTIONS)),
                *(Event(f"mark {k}", partial(passed, k=k), 1) for k in range(3)), Event("tick 6", lambda t, x, ctx: ctx.ticks - 5.5, 1)]

    def stops(self, t, ctx):
        return torch.cat([self.marks.expand(len(t), -1), next_tick(t, self.period)], dim=-1)

    def observe(self, t, x, ctx):
        return torch.cat([t, ctx.ticks], dim=-1)


class Counter(nn.Module):
    """A flight computer that counts, and calls for Python at every seventh tick."""

    def forward(self, t, x, ctx, out, noise):
        ticks = ctx.ticks + 1.0
        return (torch.remainder(ticks, 7.0) == 0.0).to(t.dtype), replace(ctx, ticks=ticks, noise=ctx.noise + noise.sum(-1, keepdim=True))


class Bench:
    """Throws balls and watches them, as the simulator does with rockets."""

    KINDS = (QUIET, MARKED, FOR_PYTHON, TICK)

    def __init__(self, plant, waves, marks, period, numbers):
        self.plant, self.laws, self.counter, self.numbers = plant, Waves(waves, marks, period, plant.mass.air_mass.dtype), Counter(), numbers
        self.marks: list[tuple[int, float]] = []

    def on_stop(self, t, x, ctx, hit):
        tick = hit[:, 3:]
        if bool(tick.any()):
            _, after = self.counter(t, x, ctx, None, self.noise(t))
            ctx = replace(ctx, ticks=torch.where(tick, after.ticks, ctx.ticks), noise=torch.where(tick, after.noise, ctx.noise))
        self.marks += [(row, float(t[row])) for row in hit[:, 1].nonzero()[:, 0].tolist()]
        return x, replace(ctx, passed=ctx.passed | hit[:, :3], calls=torch.where(torch.floor(ctx.ticks / 7.0) > ctx.calls, ctx.calls + 1.0, ctx.calls))

    def noise(self, t):
        return self.numbers[torch.arange(len(t)), (t[:, 0] / self.laws.period).round().long()]

    def random_numbers(self, t, ctx):
        ticks = (self.laws.stops(t, ctx)[:, 3] / self.laws.period).round().long()
        return [self.numbers[row, tick:tick + 9].numpy() for row, tick in enumerate(ticks.tolist())]

    def catch_up(self, t, x, ctx, marks):
        self.marks += list(zip(marks[0].tolist(), marks[1][:, 0].tolist()))

    def throw(self, start, end, speed, shortcut=True, **options):
        self.marks.clear()
        like, rows = start, len(start)
        ctx = Carried(like.new_zeros(rows, self.plant.controls.dim), self.plant.context(EpisodeParams.nominal(rows, dtype=like.dtype)),
                      torch.zeros(rows, 3, dtype=torch.bool), *(torch.zeros_like(like) for _ in range(3)))
        x = self.plant.layout.zeros(rows, dtype=like.dtype)
        x[:, S.POS.stop - 1:S.POS.stop], x[:, S.VEL.stop - 1:S.VEL.stop] = 100.0, speed
        if shortcut:
            legs = NativeLegs(self.plant, self.laws, self.counter, self.KINDS, lambda ctx: ctx.passed)
            legs.ask(start, x, ctx)
            legs.ask_for_ticks(start, x, ctx, self.plant.evaluate(start, x, ctx.u, ctx.plant), self.noise(start))
            assert legs.functions.failure is None and legs.ticks.failure is None
        with torch.no_grad():
            return integrate(
                lambda t, x, ctx: self.plant(t, x, ctx.u, ctx.plant), start, x, ctx, t_end=end, layout=self.plant.layout, events=self.laws.events("climbing"),
                stops=self.laws.stops, on_stop=self.on_stop, observe=self.laws.observe, sample_dt=0.02, sample_from=torch.ceil(start / 0.02) * 0.02, dt_max=0.1,
                shortcut=NativeLeg(legs, "climbing", self) if shortcut else None, **options)


def random_bench(seed, cache, dtype=F64):
    """Waves of up to 2 Hz, of which some barely reach their level, for up to a dozen rows that start and end at any time."""
    rng = np.random.default_rng(seed)
    engine = CylinderMotor()
    plant = CompiledPlant(Plant(UniformEnvironment(g=G), engine, MassModel(rod_airframe(), engine)).to(dtype), background=False, cache_dir=cache)
    waves = np.column_stack([rng.uniform(3.0, 12.0, 4), rng.uniform(0.0, 6.0, 4), rng.choice([0.0, 0.4, -0.7, 0.998, -0.998], 4)])
    waves[Waves.LAST] = rng.uniform(0.5, 1.5), rng.uniform(-2.0, 0.0), 0.9
    rows = int(rng.integers(1, 13))
    start, length, speed = (torch.as_tensor(rng.uniform(*span, (rows, 1)), dtype=dtype) for span in ((0.0, 1.0), (0.3, 3.0), (-5.0, 5.0)))
    bench = Bench(plant, waves, np.sort(rng.uniform(0.2, 3.0, 3))[rng.permutation(3)], 0.05, torch.as_tensor(rng.normal(size=(rows, 90, 3)), dtype=dtype))
    return bench, start, start + length, speed


def crossings(rate, phase, level, way, start, end):
    """When a sine passes a level upwards (way 1), downwards (-1) or either way (0) between two instants."""
    turns = np.arange(-2, 20)
    up, down = (np.concatenate([[(angle + 2.0 * np.pi * n - phase) / rate for n in turns]]) for angle in (np.arcsin(level), np.pi - np.arcsin(level)))
    times = np.sort(np.concatenate([up if way >= 0 else [], down if way <= 0 else []]))
    return times[(times > start) & (times <= end)]


@pytest.mark.parametrize("shortcut", [True, False], ids=["native", "python"])
@pytest.mark.parametrize("seed", range(6))
def test_everything_that_happens_is_known_beforehand(seed, shortcut, cache):
    """Every crossing of every wave, stops of all kinds, ticks with their random numbers, samples, and the parabola of a ball."""
    bench, start, end, speed = random_bench(seed, cache)
    result, laws, period = bench.throw(start, end, speed, shortcut), bench.laws, bench.laws.period
    waves, marks = laws.waves.numpy(), laws.marks.numpy()
    noted = {row: sorted(t for r, t in bench.marks if r == row) for row in range(len(start))}
    for row in range(len(start)):
        begin, over = float(start[row]), float(end[row])
        over = min([over, *crossings(*waves[Waves.LAST], 1, begin, over)])
        assert float(result.t[row]) == pytest.approx(over, abs=2e-9)
        for k, way in enumerate(Waves.DIRECTIONS):
            mine = (result.events.row == row) & (result.events.index == k)
            np.testing.assert_allclose(np.sort(result.events.time[mine]), crossings(*waves[k], way, begin, over), atol=2e-9)
        passed = (marks > begin) & (marks < over)
        assert result.ctx.passed[row].tolist() == passed.tolist()
        np.testing.assert_allclose(noted[row], marks[1:2][passed[1:2]], atol=1e-12)
        first, last = math.floor(begin / period) + 1, math.ceil(over / period - 1e-9) - 1       # numbers of the control ticks
        jumps = [*(marks[k:k + 1][passed[k:k + 1]] for k in range(3)), period * np.arange(first + 5, last + 1)[:1]]
        for k, exact in enumerate(jumps, len(Waves.DIRECTIONS)):
            np.testing.assert_allclose(result.events.time[(result.events.row == row) & (result.events.index == k)], exact, atol=1e-12)
        assert int(result.ctx.ticks[row]) == last - first + 1 and int(result.ctx.calls[row]) == (last - first + 1) // 7
        assert float(result.ctx.noise[row]) == pytest.approx(float(bench.numbers[row, first:last + 1].sum()), abs=1e-12)
        there = result.samples.alive[:, row]
        t = result.samples.t[there, row].numpy()
        np.testing.assert_allclose(t, 0.02 * np.arange(math.ceil(begin / 0.02), math.floor(over / 0.02 + 1e-7) + 1), atol=1e-12)
        height = 100.0 + float(speed[row]) * (t - begin) - 0.5 * G * (t - begin) ** 2
        np.testing.assert_allclose(result.samples.x[there, row, 2], height, atol=1e-10)
        np.testing.assert_allclose(result.samples.observed[there, row], np.column_stack([t, np.floor(t / period + 1e-9) - first + 1]), atol=1e-9)


def same_to_the_last_bit(a, b):
    in_order = lambda s: np.lexsort((s.index.numpy(), s.row.numpy()))  # noqa: E731
    pairs = [(a.t, b.t), (a.x, b.x), (a.steps, b.steps), *((getattr(a.ctx, k), getattr(b.ctx, k)) for k in ("passed", "ticks", "noise", "calls")),
             *((getattr(a.samples, k)[in_order(a.samples)], getattr(b.samples, k)[in_order(b.samples)]) for k in ("row", "index", "states", "extras")),
             *((s[0].events.time[pick(s[0].events)], s[1].events.time[pick(s[1].events)]) for s in [(a, b)] for row in range(len(a.t)) for k in range(8)
               for pick in [lambda e, row=row, k=k: (e.row == row) & (e.index == k)])]
    return all(torch.equal(x, y) for x, y in pairs)


def test_threads_and_pauses_change_nothing(cache, monkeypatch):
    """Rows go to whichever thread is free, and after a while the driver comes back to Python in the middle of a leg."""
    bench, start, end, speed = random_bench(1, cache)
    first = bench.throw(start, end, speed)
    assert len(start) > 8 and same_to_the_last_bit(first, bench.throw(start, end, speed))
    with native_threads_only(3):
        assert same_to_the_last_bit(first, bench.throw(start, end, speed))
        monkeypatch.setattr(native, "_PATIENCE", 0.0)
        assert same_to_the_last_bit(first, bench.throw(start, end, speed))


@pytest.mark.slow
def test_fixed_steps_and_single_precision(cache):
    bench, start, end, speed = random_bench(2, cache)
    ours, theirs = (bench.throw(start, end, speed, shortcut, method=RK4) for shortcut in (True, False))
    assert ours.steps.tolist() == theirs.steps.tolist()
    np.testing.assert_allclose(ours.t, theirs.t, atol=2e-9)
    np.testing.assert_allclose(ours.x, theirs.x, atol=1e-8)
    single, *given = random_bench(2, cache, F32)
    rough = single.throw(*given, rtol=1e-4, atol=1e-5)
    assert rough.t.dtype == rough.samples.x.dtype == F32 and rough.ctx.ticks.tolist() == ours.ctx.ticks.tolist()
    np.testing.assert_allclose(rough.t, ours.t, atol=1e-5)
    np.testing.assert_allclose(rough.x[:, 2], ours.x[:, 2], atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_every_compiler_will_do(compiler, tmp_path, monkeypatch):
    """Without OpenMP, which that of a Mac does not have."""
    if not shutil.which(compiler):
        pytest.skip(f"there is no {compiler}")
    monkeypatch.setenv("CXX", compiler)
    with native_threads_only(2):
        test_everything_that_happens_is_known_beforehand(4, True, tmp_path)
