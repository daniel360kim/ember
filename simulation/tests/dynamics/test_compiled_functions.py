"""Functions of objects other than the plant in native code, such as those of a flight computer, against torch."""

import ctypes
import dataclasses
import shutil
import threading

import pytest
import torch
from torch import Tensor, nn

from ember_sim.core.params import EpisodeParams
from ember_sim.dynamics import compiled
from ember_sim.dynamics.compiled import CompiledFunctions, CompiledSource, call_rows, entry

F32, F64 = torch.float32, torch.float64

pytestmark = pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="needs a C++ compiler")


@dataclasses.dataclass(frozen=True)
class Limits:
    low: float
    high: float


@dataclasses.dataclass
class Senses:
    """What the function below is given: tensors of every shape, truths, and something that may be missing."""

    x: Tensor           # (B, 4)
    frames: Tensor      # (B, 2, 3)
    awake: Tensor       # (B, 1) bool
    weight: Tensor      # (B,)
    extra: Tensor | None = None


class Mixer(nn.Module):
    """Holds numbers in every form in which modules of a flight computer do, and a switch."""

    def __init__(self, gain=1.5, mode="soft", friction=0.0, dtype=F64):
        super().__init__()
        self.gain, self.mode, self.friction, self.levels, self.limits = gain, mode, friction, (0.2, 0.7, 3), Limits(-1.0, 0.5)
        self.register_buffer("matrix", torch.linspace(-1.0, 1.0, 12, dtype=dtype).reshape(4, 3))
        self.inner = nn.Linear(4, 4, dtype=dtype)


def mix(mixer: Mixer, senses: Senses, ep: EpisodeParams, noise: Tensor) -> dict:
    """Everything nested, and results of every shape."""
    y = mixer.gain * mixer.inner(senses.x) + noise
    y = torch.tanh(y) if mixer.mode == "soft" else y.clamp(mixer.limits.low, mixer.limits.high)
    if mixer.friction > 0:
        y = y - mixer.friction * torch.sign(y)
    turned = senses.frames @ mixer.matrix[:3]
    late = senses.x[:, :1] > mixer.levels[0]
    return {"y": y * ep.deploy_delay, "frames": turned, "facts": (late & senses.awake, late[:, 0]), "sum": y.sum(-1) * senses.weight + mixer.levels[1] * mixer.levels[2],
            "nothing": senses.extra, "senses": dataclasses.replace(senses, x=torch.where(senses.awake, y, senses.x))}


def senses(rows, dtype=F64, seed=0):
    rng = torch.Generator().manual_seed(seed)
    random = lambda *shape: torch.randn(rows, *shape, dtype=dtype, generator=rng)  # noqa: E731
    return Senses(random(4), random(2, 3), random(1) > 0, random()), EpisodeParams.nominal(rows, dtype=dtype).replace(deploy_delay=random(1)), random(4)


def close(ours, theirs, tolerance):
    if isinstance(theirs, dict):
        assert ours.keys() == theirs.keys()
        return all(close(ours[k], theirs[k], tolerance) for k in theirs)
    if isinstance(theirs, Tensor):
        return ours.shape == theirs.shape and ours.dtype == theirs.dtype and torch.allclose(ours, theirs, rtol=tolerance, atol=tolerance, equal_nan=True)
    if theirs is None:
        return ours is None
    parts = (lambda v: v) if isinstance(theirs, tuple) else lambda v: tuple(getattr(v, f.name) for f in dataclasses.fields(v))
    return type(ours) is type(theirs) and all(close(a, b, tolerance) for a, b in zip(parts(ours), parts(theirs), strict=True))


def compiled_mix(mixer, folder, dtype=F64, function=mix):
    return CompiledFunctions("mix", mixer, {"mix": function}, {"mix": senses(3, dtype, seed=9)}, background=False, cache_dir=folder)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("native")


@pytest.fixture
def builds(monkeypatch):
    """Counts how often the compiler runs."""
    calls, compile_ = [], compiled._compile
    monkeypatch.setattr(compiled, "_compile", lambda source, library: (calls.append(library.name), compile_(source, library))[1])
    return calls


@pytest.mark.parametrize("dtype, tolerance", [(F64, 1e-13), (F32, 1e-5)])
def test_nested_values_go_in_and_come_out(cache, dtype, tolerance):
    mixer = Mixer(dtype=dtype)
    fast = compiled_mix(mixer, cache, dtype)
    assert fast.wait() and fast.failure is None
    for rows in (1, 7, 64):
        given = senses(rows, dtype)
        assert close(fast("mix", *given), mix(mixer, *given), tolerance)


def test_new_numbers_are_read_and_new_structure_gets_code_of_its_own(cache, builds):
    mixer, given = Mixer(gain=0.7), senses(11)
    fast = compiled_mix(mixer, cache)
    before = len(builds)
    mixer.gain, mixer.levels, mixer.limits = 2.5, (0.9, 0.1, 3), Limits(-0.2, 0.3)
    mixer.inner.weight = nn.Parameter(0.5 * mixer.inner.weight)
    mixer.matrix.mul_(2.0)
    fast.refresh()
    assert close(fast("mix", *given), mix(mixer, *given), 1e-13)
    assert len(builds) == before, "numbers are inputs of the code"

    for change in (dict(mode="hard"), dict(friction=0.3), dict(friction=0.1)):      # the last two are on the same side of a branch in Python
        vars(mixer).update(change)
        fast.refresh()
        assert fast["mix"] is not None and close(fast("mix", *given), mix(mixer, *given), 1e-13)


@pytest.mark.parametrize("background", [True, False])
def test_changes_while_the_compiler_is_at_work(tmp_path, monkeypatch, background):
    """The first flight with a new controller may still be waiting for its code when somebody turns the gains for the next one."""
    compile_, go = compiled._compile, threading.Event()
    monkeypatch.setattr(compiled, "_compile", lambda *args: (go.wait(30), compile_(*args)))
    mixer, given = Mixer(friction=0.2), senses(6)
    fast = CompiledFunctions("mix", mixer, {"mix": mix}, {"mix": senses(3)}, background=background, cache_dir=tmp_path)
    if background:
        assert fast["mix"] is None and close(fast("mix", *given), mix(mixer, *given), 0.0), "it runs as it is until then"
    mixer.gain = 2.0
    mixer.matrix.mul_(-1.0)
    mixer.friction = 0.0        # the code that is being built has it in
    fast.refresh()
    go.set()
    assert fast.wait()
    if background:
        assert fast["mix"] is None and close(fast("mix", *given), mix(mixer, *given), 0.0)
        assert fast.wait()
    assert fast["mix"] is not None and close(fast("mix", *given), mix(mixer, *given), 1e-13)


def restless(mixer: Mixer, senses: Senses, ep: EpisodeParams, noise: Tensor) -> Tensor:
    x = senses.x
    while bool((x.abs() > 1.0).any()):
        x = 0.5 * x
    return x


def test_what_cannot_be_recorded_runs_as_it_is(cache):
    """A loop that depends on the state, as in an optimiser on board."""
    mixer, given = Mixer(), senses(5)
    fast = compiled_mix(mixer, cache, function=restless)
    assert not fast.wait() and fast["mix"] is None
    assert "branch on the state" in str(fast.failure)
    torch.testing.assert_close(fast("mix", *given), restless(mixer, *given), rtol=0, atol=0)


def test_mixed_precision_runs_as_it_is(cache):
    """Such as a network that was trained in single precision and steers a flight in double precision."""
    mixer, given = Mixer(), senses(5)
    fast = compiled_mix(mixer, cache)
    assert fast.wait()
    mixer.matrix = mixer.matrix.float()
    fast.refresh()
    assert not fast.wait() and "of one precision" in str(fast.failure)
    fast = compiled_mix(mixer, cache)
    assert not fast.wait() and "of one precision" in str(fast.failure)


def operators(mixer: Mixer, x: Tensor, y: Tensor, w: Tensor) -> dict:
    """Operators that have a rule though torch could express them in simpler ones, which takes it a second at the first time."""
    pairs, wide = x.unflatten(1, (2, 2)), torch.sin(x[:, :1] * torch.linspace(-1.0, 1.0, 64, dtype=x.dtype))
    return {
        "lerp": torch.lerp(x, y, w), "lerp by a number": torch.lerp(x, y, 0.3), "lerp the long way": torch.lerp(x, y, 0.7),
        "addcmul": torch.addcmul(x, y, w), "addcmul scaled": torch.addcmul(x, y, w, value=-2.0), "sinc": torch.sinc(w), "round": torch.round(4.0 * w),
        "remainder": torch.remainder(4.0 * x, 1.5), "negative remainder": torch.remainder(x, -w),
        "addmm": torch.addmm(x[:, :3], y, mixer.matrix, beta=0.5, alpha=3.0), "wide addmm": torch.addmm(x[:, :3], wide, mixer.matrix.repeat(16, 1)),
        "baddbmm": torch.baddbmm(pairs, pairs, y.unflatten(1, (2, 2)), beta=2.0, alpha=0.1),
    }


@pytest.mark.parametrize("dtype, tolerance", [(F64, 1e-13), (F32, 1e-5)])
def test_operators(cache, dtype, tolerance):
    mixer, rng = Mixer(dtype=dtype), torch.Generator().manual_seed(1)
    x, y, w = (torch.randn(40, 4, dtype=dtype, generator=rng) for _ in range(3))
    w[:6, 0] = torch.tensor([0.0, 0.5, 1.0, -0.5, 0.125, 0.375], dtype=dtype)       # ends, where the interpolation turns round, halves to be rounded
    fast = CompiledFunctions("operators", mixer, {"f": operators}, {"f": (x, y, w)}, background=False, cache_dir=cache)
    assert fast.failure is None and fast["f"] is not None
    assert close(fast("f", x, y, w), operators(mixer, x, y, w), tolerance)


def test_a_library_written_by_hand(tmp_path, builds):
    source = 'extern "C" real total(const real* v) { V sum{}; EACH sum[l] = v[l]; real s = 0; EACH s += sum[l]; return s; }\n'
    for _ in range(2):
        library = CompiledSource("sum", source, F64, background=False, cache_dir=tmp_path).library
    assert len(builds) == 1
    library.total.argtypes, library.total.restype = [ctypes.c_void_p], ctypes.c_double
    values = torch.arange(8, dtype=F64)
    assert library.total(values.data_ptr()) == 28.0
    broken = CompiledSource("sum", "no C++ at all", F64, background=False, cache_dir=tmp_path)
    assert not broken.wait() and broken.library is None


class Factors(ctypes.Structure):
    _fields_ = [("gain", ctypes.c_double), ("shift", ctypes.c_float)]


class Caller(nn.Module):
    """A controller that leaves its work to a C function."""

    def __init__(self, function):
        super().__init__()
        self.entry = entry(function, Factors(2.0, 0.5))


def call(caller: Caller, x: Tensor) -> tuple[Tensor, Tensor]:
    return call_rows(caller.entry, torch.cat([x, 2.0 * x[:, :1]], dim=-1), 2).split(1, dim=-1)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_code_from_elsewhere_is_called_from_native_code(tmp_path, dtype):
    """It gets a row for every rocket, whatever the precision, and only one from a rocket that flies alone and is therefore in every lane."""
    source = """struct Factors { double gain; float shift; };
        extern "C" { int rows_seen = 0; }
        extern "C" void work(int rows, const Factors* factors, const double* in, double* out) {
          for (rows_seen += rows; rows--; in += 4, out += 2) { out[0] = factors->gain * (in[0] + in[3]); out[1] = in[1] * in[2] + factors->shift; }
        }
"""
    library = CompiledSource("elsewhere", source, dtype, background=False, cache_dir=tmp_path).library
    seen, x = ctypes.c_int.in_dll(library, "rows_seen"), torch.randn(20, 3, dtype=dtype, generator=torch.Generator().manual_seed(2))
    caller, expected = Caller(library.work), (6.0 * x[:, :1], x[:, 1:2] * x[:, 2:] + 0.5)
    fast = CompiledFunctions("call", caller, {"call": call}, {"call": (x[:2],)}, background=False, cache_dir=tmp_path)
    assert fast.failure is None
    for function in (lambda x: call(caller, x), lambda x: fast("call", x)):
        for ours, exact in zip(function(x), expected):
            torch.testing.assert_close(ours, exact)
    before = seen.value
    fast("call", x[:1])
    assert seen.value == before + 1


def test_threads_share_the_work(tmp_path):
    """``share`` runs a task once for every number, whatever happens on the way."""
    source = 'extern "C" void mark(int threads, int64_t* seen) { share(threads, [&](int k) { seen[k] += k + 1; }); }\n'
    library = CompiledSource("share", source, F64, background=False, cache_dir=tmp_path).library
    library.mark.argtypes, library.mark.restype = [ctypes.c_int, ctypes.c_void_p], None
    for threads in (1, 2, 7):
        seen = torch.zeros(threads, dtype=torch.long)
        library.mark(threads, seen.data_ptr())
        assert seen.tolist() == list(range(1, threads + 1))


def test_native_code_may_have_all_threads():
    """Torch gets its own back afterwards, whatever happens."""
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        assert compiled.threads() == 3
        with pytest.raises(ZeroDivisionError), compiled.native_threads_only():
            assert (compiled.threads(), torch.get_num_threads()) == (3, 1)
            with compiled.native_threads_only(2):
                assert (compiled.threads(), torch.get_num_threads()) == (2, 1)
            assert compiled.threads() == 3
            1 / 0
        assert (compiled.threads(), torch.get_num_threads()) == (3, 3)
    finally:
        torch.set_num_threads(before)
