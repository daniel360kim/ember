"""Native code against the eager plant it is made from, and the promises made about its cache."""

import contextlib
import copy
import dataclasses
import enum
import gc
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as forward_ad
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.integrate import rk4_step
from ember_sim.core.params import PARAMS, EpisodeParams
from ember_sim.core.state import S
from ember_sim.core.types import Loads
from ember_sim.dynamics import compiled
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.dynamics.compiled import CompiledPlant
from ember_sim.dynamics.interfaces import NEVER, EpisodeContext, ModuleOutput, PlantModule
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import LaunchGuide, Plant
from ember_sim.environment import build_environment
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.sim.adaptive import Event, integrate
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import Airbrakes, EnvironmentSpec, FinControl, LaunchSpec, ReactionWheel, Stage, VehicleSpec
from ember_sim.spec.environment import Gust, Turbulence, Wind
from ember_sim.spec.vehicle import BodyTube, FinSet, Gimbal, MotorMount, NoseCone, Structure

F32, F64 = torch.float32, torch.float64
SIMULATION = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="needs a C++ compiler")


# --- helpers ------------------------------------------------------------------------------------------


def rod(friction=0.0, modules=(), environment=None, **motor):
    """A small rocket on a rail, whose code builds in a second."""
    engine = CylinderMotor(**{"thrust": 30.0, "gimbaled": True, **motor})
    guide = LaunchGuide((0.0, 0.1, 1.0), 2.0, friction=friction)
    return Plant(environment or UniformEnvironment(g=9.81, rho=1.2), engine, MassModel(rod_airframe(), engine, pivot=0.05),
                 servo=GimbalServo(Gimbal(pivot=0.05)), guide=guide, modules=modules)


def shipped(name, **launch):
    return compile_vehicle(load_vehicle(SIMULATION / "configs" / "vehicles" / f"{name}.yaml"), launch=LaunchSpec(**launch)).plant


def conditions(plant, rows, seed=0, dtype=F64):
    """Dispersed rockets in all phases of a flight."""
    rng = np.random.default_rng(seed)
    tensor = lambda a: torch.as_tensor(np.asarray(a, float).reshape(rows, -1), dtype=dtype)  # noqa: E731
    ep = EpisodeParams(tensor(np.concatenate([rng.uniform(*p.spread, (rows, p.size)) for p in PARAMS], axis=1)))
    ctx = plant.context(ep)
    x = plant.layout.zeros(rows, dtype=dtype)
    x[:, S.POS], x[:, S.VEL], x[:, S.OMEGA] = tensor(rng.normal(size=(rows, 3)) * 50 + [0, 0, 200]), tensor(rng.normal(size=(rows, 3)) * 15), tensor(rng.normal(size=(rows, 3)))
    x[:, S.QUAT] = torch.nn.functional.normalize(x[:, S.QUAT] + tensor(0.4 * rng.normal(size=(rows, 4))), dim=-1)
    x[:, S.GIMBAL], x[:, S.GIMBAL_RATE] = tensor(0.05 * rng.normal(size=(rows, 2))), tensor(rng.normal(size=(rows, 2)))
    x[:, S.BASE:] = tensor(0.05 * rng.random((rows, plant.layout.dim - S.BASE)))
    t, lit, opened = tensor(rng.uniform(0, 4, rows)), rng.random((rows, ctx.t_ignite.shape[1])), rng.random((rows, ctx.t_deploy.shape[1]))
    ctx = ctx.replace(on_rail=ctx.on_rail * tensor(rng.random(rows) < 0.3), fill_time=tensor(0.2 + opened),
                      t_ignite=torch.where(tensor(lit) < 0.7, tensor(lit) * t, NEVER), t_deploy=torch.where(tensor(opened) < 0.5, tensor(opened) * t, NEVER))
    return t, x, tensor(0.1 * rng.normal(size=(rows, plant.controls.dim))), ctx


def some_of(conditions, rows):
    *tensors, ctx = conditions
    return *(v[rows] for v in tensors), EpisodeContext(EpisodeParams(ctx.ep.data[rows]), *(getattr(ctx, k)[rows] for k in ("t_ignite", "on_rail", "t_deploy", "fill_time")))


def tensors(value, path=""):
    if isinstance(value, torch.Tensor):
        return {path: value}
    parts = value.items() if isinstance(value, dict) else ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))
    return {k: v for name, part in parts for k, v in tensors(part, f"{path}.{name}").items()}


def assert_same(a, b, rtol=1e-11):
    """Equal up to a fraction of the largest value of each tensor, or of 1 in the units used."""
    assert a.keys() == b.keys()
    for name, eager in b.items():
        assert a[name].shape == eager.shape, name
        if eager.numel():
            eager = eager.detach()
            assert float((a[name].detach() - eager).abs().max()) <= rtol * max(1.0, float(eager.abs().max())), name


@contextlib.contextmanager
def without_the_eager_plant(fast):
    evaluate, calls = fast.plant.evaluate, []
    fast.plant.evaluate = lambda *a: (calls.append(a), evaluate(*a))[1]
    try:
        yield
    finally:
        del fast.plant.evaluate
    assert not calls, "the eager plant was called"


def native(fast, call):
    """The result of a call, once its code is there, and proof that the eager plant had no part in it."""
    call()                  # asks for the code
    assert fast.wait()
    with without_the_eager_plant(fast):
        return call()


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("native")


@pytest.fixture(scope="module")
def small(cache):
    plant = rod()
    return plant, CompiledPlant(plant, background=False, cache_dir=cache)


@pytest.fixture(scope="module")
def atlas(cache):
    plant = shipped("atlas", mode="pad")
    return plant, CompiledPlant(plant, background=False, cache_dir=cache)


# --- the same numbers ------------------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 3, 8, 45, 600])
def test_everything_the_plant_says_is_the_same(atlas, rows):
    plant, fast = atlas
    given, threads = conditions(plant, rows, seed=rows), torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        assert_same(tensors(native(fast, lambda: fast.evaluate(*given))), tensors(plant.evaluate(*given)))
        assert_same({"xdot": native(fast, lambda: fast(*given))}, {"xdot": plant(*given)})
    finally:
        torch.set_num_threads(threads)


def differentiate(function, plant, rows):
    """Gradients of a random combination of all outputs with respect to every input."""
    t, x, u, ctx = conditions(plant, rows, seed=5)
    inputs = [v.clone().requires_grad_() for v in (t, x, u, ctx.ep.data, ctx.t_ignite, ctx.t_deploy, ctx.fill_time)]
    t, x, u, parameters, t_ignite, t_deploy, fill_time = inputs
    outputs = function(t, x, u, EpisodeContext(EpisodeParams(parameters), t_ignite, ctx.on_rail, t_deploy, fill_time))
    generator = torch.Generator().manual_seed(0)
    total = sum((v * torch.randn(v.shape, generator=generator, dtype=v.dtype)).sum() / (1.0 + v.detach().abs().max()) for v in tensors(outputs).values() if v.numel())
    gradients = torch.autograd.grad(total, inputs, allow_unused=True, materialize_grads=True)
    return dict(zip(("t", "x", "u", "parameters", "t_ignite", "t_deploy", "fill_time"), gradients))


def test_the_attitude_on_the_pad(atlas):
    """Where the state derivative is needed to balance the rocket, it comes from native code."""
    plant, fast = atlas
    ctx = conditions(plant, 5)[3]
    with without_the_eager_plant(fast):
        ours = fast.launch_state(ctx, 0.3)
    assert_same({"x": ours}, {"x": plant.launch_state(ctx, 0.3)})


def test_gradients_are_those_of_autograd(small):
    plant, fast = small
    ours, eager = native(fast, lambda: differentiate(fast.evaluate, plant, 40)), differentiate(plant.evaluate, plant, 40)
    assert_same(ours, eager, rtol=1e-10)
    assert all(eager[k].abs().max() > 1e-6 for k in ("t", "x", "u", "parameters"))
    assert_same(differentiate(lambda *a: {"xdot": fast(*a)}, plant, 7), differentiate(lambda *a: {"xdot": plant(*a)}, plant, 7), rtol=1e-10)


def test_steps_and_the_gradient_through_many_of_them(small):
    plant, fast = small

    def fly(step):
        t, x, u, ctx = conditions(plant, 20, seed=2)
        x0, parameters = x.requires_grad_(), ctx.ep.data.requires_grad_()
        ctx = ctx.replace(ep=EpisodeParams(parameters))
        x = x0
        for _ in range(5):
            x, t = step(t, x, u, ctx, 0.004), t + 0.004
        return {"x": x, **dict(zip(("x0", "parameters"), torch.autograd.grad(x[:, :13].square().sum(), (x0, parameters))))}

    assert_same(native(fast, lambda: fly(fast.step)), fly(lambda t, x, u, ctx, dt: rk4_step(lambda t, x: plant(t, x, u, ctx), t, x, dt)), rtol=1e-9)


def single_precision_error(exact, eager, folder):
    """Rounding errors (native, eager, size) of every output in float32, against the eager plant in float64."""
    given = conditions(exact, 200)
    truth = tensors(exact.evaluate(*given))
    held = (getattr(given[3], k).float() for k in ("t_ignite", "on_rail", "t_deploy", "fill_time"))
    single = [*(v.float() for v in given[:3]), EpisodeContext(given[3].ep.to(F32), *held)]
    fast = CompiledPlant(eager.to(F32), background=False, cache_dir=folder)
    ours, theirs = tensors(native(fast, lambda: fast.evaluate(*single))), tensors(eager.evaluate(*single))
    assert fast(*single).dtype == F32
    return {name: (*(float((v[name].double() - value).square().mean().sqrt()) for v in (ours, theirs)), float(value.abs().max())) for name, value in truth.items() if value.numel()}


def test_single_precision_is_as_good_as_the_eager_plant(cache):
    for name, (ours, theirs, size) in single_precision_error(rod(), rod(), cache).items():
        assert ours <= 1.5 * theirs + 2e-7 * size, name


def test_a_diverged_row_does_not_disturb_the_others(atlas):
    plant, fast = atlas
    t, x, u, ctx = conditions(plant, 9)
    clean = fast(t, x, u, ctx)
    x = x.clone()
    x[4] = float("nan")
    out = fast(t, x, u, ctx)
    others = torch.arange(9) != 4
    torch.testing.assert_close(out[others], clean[others], rtol=0, atol=0)
    assert not torch.isfinite(out[4]).all()


class Layer(PlantModule):
    """A push that is a wide sum over neurons, of which some may be of another kind than the others."""

    def __init__(self, unlike=0):
        super().__init__()
        rng = np.random.default_rng(3)
        self.unlike = unlike
        for name, shape in (("into", (128, 6)), ("offset", (128,)), ("out", (3, 128))):
            self.register_buffer(name, torch.as_tensor(rng.normal(size=shape)))

    def contribute(self, k, ctx):
        reach = torch.nn.functional.linear(k.x[:, 7:13], 0.1 * self.into, self.offset)
        neurons = torch.cat([torch.tanh(reach[:, self.unlike:]), torch.cos(reach[:, :self.unlike])], dim=-1)
        push = torch.nn.functional.linear(neurons, self.out)
        return ModuleOutput(Loads(push, torch.zeros_like(push)))


def turbulent():
    return build_environment(EnvironmentSpec(turbulence=Turbulence(model="dryden", sigma=2.0)))


@pytest.mark.parametrize("part, loops", [(lambda: dict(modules=(Layer(),)), 1), (lambda: dict(modules=(Layer(unlike=1),)), 0),
                                         (lambda: dict(environment=turbulent()), 1)], ids=["neurons", "two kinds of neurons", "waves"])
def test_wide_sums(cache, monkeypatch, part, loops):
    """Many terms that are alike become a loop, in which a rocket comes out the same whoever flies next to it."""
    sources, compile_ = [], compiled._compile
    monkeypatch.setattr(compiled, "_compile", lambda source, library: (sources.append(source), compile_(source, library)))
    plant = rod(**part())
    fast, given = CompiledPlant(plant, background=False, cache_dir=cache), conditions(plant, 21)
    together = native(fast, lambda: fast(*given))
    assert_same({"xdot": together}, {"xdot": plant(*given)})
    assert [len(re.findall("= terms<", source)) for source in sources] == [loops]
    alone = [fast(*some_of(given, slice(i, i + 1))) for i in range(21)]
    torch.testing.assert_close(torch.cat(alone), together, rtol=0, atol=0)


# --- functions of the derivative -----------------------------------------------------------------------------


def circle(f, t, x):
    """Has nothing to do with the plant."""
    return torch.sin(t), torch.cos(t)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_sine_and_cosine(cache, dtype):
    """They are written out in the template, for compilers that have none for vectors. They are as good as the angle is known."""
    plant = rod().to(dtype)
    fast = CompiledPlant(plant, background=False, cache_dir=cache)
    t = torch.as_tensor(np.concatenate([np.linspace(-20.0, 20.0, 4001), np.pi * np.arange(-9, 9) / 2, np.geomspace(1e-9, 1e5, 4000)]), dtype=dtype)[:, None]
    _, x, u, ctx = conditions(plant, len(t), dtype=dtype)
    ours, angle = native(fast, lambda: fast.run(circle, (t, x), u, ctx)), t[:, 0].double().numpy()
    for mine, exact in zip(ours, (np.sin(angle), np.cos(angle))):
        assert (np.abs(mine[:, 0].double().numpy() - exact) <= torch.finfo(dtype).eps * (4.0 + np.abs(angle))).all()


def two_stages(f, t, x, dt, *, share):
    """A family of second-order methods; ``share`` is where in the step the second stage lies."""
    k1 = f(t, x)
    if share == 1.0:
        return x + 0.5 * dt * (k1 + f(t + dt, x + dt * k1)), t + dt
    k2 = f(t + share * dt, x + share * dt * k1)
    return x + dt * ((1.0 - 0.5 / share) * k1 + 0.5 / share * k2), t + dt


@pytest.mark.parametrize("share", [0.5, 1.0])
def test_any_function_of_the_derivative_can_be_native(small, share):
    plant, fast = small
    t, x, u, ctx = conditions(plant, 11)
    ours = native(fast, lambda: fast.run(two_stages, (t, x, 0.01), u, ctx, share=share))
    expected = two_stages(lambda t, x: plant(t, x, u, ctx), t, x, torch.full_like(t, 0.01), share=share)
    assert_same(dict(enumerate(ours)), dict(enumerate(expected)))


def test_only_functions_that_cannot_change_unnoticed_are_accepted(small):
    t, x, u, ctx = conditions(small[0], 2)
    with pytest.raises(TypeError, match="top level"):
        small[1].run(lambda f, t, x: (f(t, x),), (t, x), u, ctx)


class Held:
    """The plant under a constant command, in the form that ``integrate`` wants."""

    def __init__(self, fast, u):
        self.fast, self.u = fast, u

    def __call__(self, t, x, ctx):
        return self.fast(t, x, self.u, ctx)

    def run(self, function, inputs, ctx, **structure):
        return self.fast.run(function, inputs, self.u, ctx, **structure)


def test_adaptive_integration_in_whole_native_steps(cache):
    """Off a rail, through burnout, to the top, by rockets that start one after the other."""
    plant = rod(prop_mass=0.05, ve=900.0)
    fast = CompiledPlant(plant, background=False, cache_dir=cache)
    ep = EpisodeParams.nominal(3, dtype=F64).replace(cg_offset=torch.tensor([[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0], [0.0, 2e-3, 0.0]], dtype=F64))
    start = torch.tensor([[0.0], [0.13], [0.5]], dtype=F64)
    ctx = plant.context(ep).replace(t_ignite=start)
    x0, u = plant.launch_state(ctx), torch.zeros(3, 2, dtype=F64)
    burn = float(plant.propulsion.burn_time[0])

    def release(t, x, ctx, fired):
        return x, ctx.replace(on_rail=torch.where(fired["rail_exit"], 0.0, ctx.on_rail))

    def fly(f):
        return integrate(f, start, x0, ctx, t_end=20.0, layout=plant.layout, dt_max=0.2, stops=lambda t, c: c.t_ignite + burn, on_event=release, sample_dt=0.05, events=[
            Event("rail_exit", lambda t, x, c: (x[:, S.POS] - x0[:, S.POS]).norm(dim=-1) - 2.0, 1),
            Event("apogee", lambda t, x, c: torch.where(c.on_rail[:, 0] > 0.5, 1.0, x[:, 9]), -1, terminal=True)])

    ours, eager = native(fast, lambda: fly(Held(fast, u))), fly(lambda t, x, c: plant(t, x, u, c))
    assert len(eager.events.time) == 6
    assert ours.steps.tolist() == eager.steps.tolist() and ours.evaluations == eager.evaluations
    assert_same(*({"t": s.t, "x": s.x, "events": s.events.time, "samples": s.samples.x} for s in (ours, eager)), rtol=1e-9)


# --- one library for many vehicles ------------------------------------------------------------------------------


def files(folder):
    return {f.name for f in folder.iterdir()}


def test_vehicles_that_differ_in_numbers_share_a_library(atlas, cache):
    spec = load_vehicle(SIMULATION / "configs" / "vehicles" / "atlas.yaml")
    stage = spec.stages[0]
    nose, tube = stage.body
    body = [nose.model_copy(update={"length": 0.2, "diameter": 0.09}), tube.model_copy(update={"length": 0.6, "diameter": 0.09})]
    mount = stage.motors[0].model_copy(update={"gimbal": stage.motors[0].gimbal.model_copy(update={"limit_deg": 9.0, "time_constant": 0.05, "damping_ratio": 0.7})})
    parts = [p.model_copy(update={"mass": 0.11}) if p.name == "battery" else p for p in stage.parts]
    other = spec.model_copy(update={"stages": [stage.model_copy(update={"body": body, "motors": [mount], "parts": parts})]})
    plant = compile_vehicle(other, EnvironmentSpec(wind=Wind(model="log", speed=7.0)), LaunchSpec(mode="rail", rail_length=3.0, elevation_deg=80)).plant
    before, given = files(cache), conditions(plant, 50)
    fast = CompiledPlant(plant, background=False, cache_dir=cache)
    assert_same(tensors(native(fast, lambda: fast.evaluate(*given))), tensors(plant.evaluate(*given)))
    assert files(cache) == before
    assert float((atlas[0](*given) - plant(*given)).abs().max()) > 0.1, "they should be different rockets"


class Selective(PlantModule):
    """A push that depends on data of all the kinds that are not real numbers."""

    Sense = enum.Enum("Sense", "FORWARD BACKWARD")

    def __init__(self, sense="BACKWARD", tables=(0, 1, 0)):
        super().__init__()
        self.sense = self.Sense[sense]
        self.register_buffer("rows", torch.tensor([2, 0], dtype=torch.int32))
        self.register_buffer("enabled", torch.tensor([True, False]))
        distinct = [torch.eye(3, dtype=F64) * scale for scale in (0.5, 0.7)]
        self.first, self.second, self.third = (distinct[k] for k in tables)

    def contribute(self, k, ctx):
        pushes = self.first[self.rows] + 2.0 * self.second[self.rows] + 4.0 * self.third[self.rows]
        push = torch.where(self.enabled.unsqueeze(-1), pushes, 0.0).sum(0) * (1.0 if self.sense is self.Sense.FORWARD else -1.0)
        return ModuleOutput(Loads(push * torch.tanh(k.x[:, 7:8]), torch.zeros_like(k.x[:, :3])))


def test_which_tables_are_the_same_is_part_of_the_structure():
    """A shared table is one input of the program, so the wiring has to be known."""
    structure = lambda plant: compiled._separate(plant, lambda path, value: value, frozenset())[1]  # noqa: E731
    a, b = (structure(Selective(tables=tables)) for tables in ((0, 1, 0), (0, 1, 1)))
    assert a != b and a == structure(Selective(tables=(1, 0, 1)))


# --- the cache -----------------------------------------------------------------------------------------------------


@pytest.fixture
def builds(monkeypatch):
    """Counts how often the compiler runs."""
    calls, compile_ = [], compiled._compile
    monkeypatch.setattr(compiled, "_compile", lambda source, library: (calls.append(library.name), compile_(source, library))[1])
    return calls


@pytest.fixture
def filled(small, cache, tmp_path):
    """A cache with the code of the small rocket, for gradients too, and nothing else."""
    assert small[1].wait(gradient=True)
    folder = tmp_path / "native"
    folder.mkdir()
    for library in small[1]._libraries.values():
        for file in cache.glob(f"{library.name}*"):
            shutil.copy(file, folder)
    return folder


def put(content, path):
    """Exchange a file. Writing into the old one would pull the code out from under this process, which has it loaded."""
    path.unlink()
    path.write_bytes(content)


def assert_native_rod(folder, **kw):
    plant = rod(**kw)
    fast = CompiledPlant(plant, background=False, cache_dir=folder)
    given = conditions(plant, 20)
    assert_same({"xdot": native(fast, lambda: fast(*given))}, {"xdot": plant(*given)})


def test_the_compiler_runs_once_per_structure_and_source(filled, builds, monkeypatch):
    before = files(filled)
    assert_native_rod(filled, thrust=50.0, prop_mass=0.8)
    assert len(builds) == 0
    umask = os.umask(0o002)
    try:
        for friction in (0.3, 0.3):         # Python code branches on this number, so it is compiled in
            assert_native_rod(filled, friction=friction)
        assert len(builds) == 1
    finally:
        os.umask(umask)
    monkeypatch.setattr(compiled, "_SOURCE", "edited")
    for _ in range(2):
        assert_native_rod(filled, modules=(Selective(),))
    assert len(builds) == 2
    added = files(filled) - before
    assert sorted(Path(name).suffix for name in added) == [".json", ".json", ".so", ".so"]
    if os.name != "nt":
        assert all((filled / name).stat().st_mode & 0o777 == 0o600 for name in added), "only the user may change them"


def test_two_processes_that_build_the_same_do_not_spoil_it(tmp_path, monkeypatch):
    """As on Windows, where no two builds are alike and nothing can take the place of a library that somebody has loaded."""
    compile_, replace, find = compiled._compile, os.replace, compiled._Library._find

    def never_alike(source, library):
        compile_(source, library)
        with library.open("ab") as file:
            file.write(os.urandom(8))

    def replace_what_is_free(source, target):
        if Path(target).suffix == ".so" and Path(target).exists():
            raise PermissionError(13, "in use")
        replace(source, target)

    monkeypatch.setattr(compiled, "_compile", never_alike)
    monkeypatch.setattr("ember_sim.files.os.replace", replace_what_is_free)
    with monkeypatch.context() as at_the_same_time:
        at_the_same_time.setattr(compiled._Library, "_find", lambda self: (find(self), None)[1])
        for _ in range(2):
            assert_native_rod(tmp_path)

    def refuse(source, library):
        raise compiled._Unsupported("it is there already")

    monkeypatch.setattr(compiled, "_compile", refuse)
    assert_native_rod(tmp_path)


def damaged(library, monkeypatch):
    put(library.read_bytes()[:-100], library)


def exchanged(library, monkeypatch):
    """It would crash if it were called, because it expects other data."""
    other, = library.parent.glob("gradient-*.so")
    for suffix in (".so", ".json"):
        put(other.with_suffix(suffix).read_bytes(), library.with_suffix(suffix))


def of_other_physics(library, monkeypatch):
    """As if the hash had missed a change of the source."""
    sample = UniformEnvironment.sample
    monkeypatch.setattr(UniformEnvironment, "sample", lambda self, t, pos, ep: dataclasses.replace(sample(self, t, pos, ep), gravity_w=1.001 * self.g.expand_as(pos)))


@pytest.mark.parametrize("wrong", [damaged, exchanged, of_other_physics])
def test_a_library_that_is_not_right_is_never_used(filled, monkeypatch, wrong):
    library, = filled.glob("plant-*.so")
    wrong(library, monkeypatch)
    asked = []

    def refuse(source, library):
        asked.append(library)
        raise compiled._Unsupported("not today")

    monkeypatch.setattr(compiled, "_compile", refuse)
    plant = rod()
    with pytest.warns(RuntimeWarning, match="not today"):
        fast = CompiledPlant(plant, background=False, cache_dir=filled)
    assert len(asked) == 1, "it should have been built again"
    given = conditions(plant, 3)
    torch.testing.assert_close(fast(*given), plant(*given), rtol=0, atol=0)


@pytest.mark.skipif(os.name == "nt", reason="who may write to a folder is not a matter of mode bits there")
def test_a_folder_that_others_can_write_to_is_refused(tmp_path):
    folder = tmp_path / "shared"
    folder.mkdir()
    folder.chmod(0o777)
    plant = rod()
    with pytest.warns(RuntimeWarning, match="chmod go-w"):
        fast = CompiledPlant(plant, background=False, cache_dir=folder)
    given = conditions(plant, 3)
    torch.testing.assert_close(fast(*given), plant(*given), rtol=0, atol=0)
    assert not files(folder)


def test_only_libraries_unused_for_a_month_are_removed(tmp_path):
    library = f"plant-{'0' * 32}-{'1' * 16}"
    (tmp_path / f"plant-{'2' * 32}-abcdefgh").mkdir()       # by a process that was killed at work
    for name in (f"{library}.so", f"{library}.json", "thesis.so", "plant-notes.json"):
        (tmp_path / name).write_text("")
    for path in tmp_path.iterdir():
        os.utime(path, (time.time() - 31 * 86400,) * 2)
    recent = tmp_path / f"rk4-{'3' * 32}-{'4' * 16}.so"
    recent.write_text("")
    compiled._tidy(tmp_path)
    assert files(tmp_path) == {recent.name, "thesis.so", "plant-notes.json"}


def test_the_eager_plant_serves_while_the_code_is_built(filled, monkeypatch):
    for file in filled.glob("plant-*"):         # but the code for gradients is still there
        file.unlink()
    go, compile_ = threading.Event(), compiled._compile
    monkeypatch.setattr(compiled, "_compile", lambda source, library: (go.wait(30), compile_(source, library))[1])
    plant = rod()
    fast = CompiledPlant(plant, cache_dir=filled)
    given = conditions(plant, 3)
    torch.testing.assert_close(fast(*given), plant(*given), rtol=0, atol=0)
    torch.testing.assert_close(fast.step(*given, 0.01), rk4_step(lambda t, x: plant(t, x, *given[2:]), *given[:2], 0.01))
    assert not list(filled.glob("plant-*.so"))
    go.set()
    assert fast.wait(gradient=True)
    with without_the_eager_plant(fast):
        xdot, gradients = fast(*given), differentiate(fast.evaluate, plant, 3)
    assert_same({"xdot": xdot}, {"xdot": plant(*given)})
    assert_same(gradients, differentiate(plant.evaluate, plant, 3), rtol=1e-10)


@pytest.mark.parametrize("twin", [copy.deepcopy, lambda fast: pickle.loads(pickle.dumps(fast))])
def test_copies_find_the_code_again(filled, builds, twin):
    plant = rod()
    fast, given = twin(CompiledPlant(plant, background=False, cache_dir=filled)), conditions(plant, 3)
    assert_same({"xdot": native(fast, lambda: fast(*given))}, {"xdot": plant(*given)})
    assert not builds


def test_random_numbers_of_the_caller_are_left_alone(filled):
    state = torch.get_rng_state()
    fast = CompiledPlant(rod(), background=False, cache_dir=filled)
    assert fast.wait(gradient=True)
    assert torch.equal(torch.get_rng_state(), state)


def test_a_gradient_can_be_computed_after_the_plant_is_gone(filled):
    """The native code reads the numbers of the vehicle where they are, so somebody has to keep them."""
    plant = rod()
    t, x, u, ctx = conditions(plant, 20)

    def loss(f):
        leaf = x.clone().requires_grad_()
        return leaf, f(leaf).square().sum()

    ours, theirs = loss(lambda x: CompiledPlant(plant, background=False, cache_dir=filled).step(t, x, u, ctx, 0.01)), loss(lambda x: rk4_step(lambda t, x: plant(t, x, u, ctx), t, x, 0.01))
    gc.collect()
    rubble = [torch.full((n,), 7.0, dtype=F64) for n in (1, 2, 3, 6, 9, 18) for _ in range(200)]      # takes the place of what has been freed
    for leaf, total in (ours, theirs):
        total.backward()
    assert_same({"x": ours[0].grad}, {"x": theirs[0].grad}, rtol=1e-10)
    del rubble


# --- when it does not work -------------------------------------------------------------------------------------------


class Exotic(PlantModule):
    """Uses an operator that nobody has needed so far."""

    def contribute(self, k, ctx):
        push = torch.special.erfinv(0.1 * torch.tanh(k.x[:, S.VEL]))
        return ModuleOutput(Loads(push, torch.zeros_like(push)))


def assert_eager_with_one_warning(plant, folder, match):
    given = conditions(plant, 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fast = CompiledPlant(plant, background=False, cache_dir=folder)
        for _ in range(2):
            torch.testing.assert_close(fast(*given), plant(*given), rtol=0, atol=0)
            fast.step(*given, 0.01)
    assert len(caught) == 1 and match in str(caught[0].message), [str(w.message) for w in caught]
    assert not fast.wait()


def test_without_a_compiler_the_eager_plant_carries_on(tmp_path, monkeypatch):
    monkeypatch.setattr(compiled.shutil, "which", lambda name: None)
    assert_eager_with_one_warning(rod(), tmp_path, "install g++ or clang++")


@pytest.mark.skipif(sys.platform == "win32", reason="nothing is stopped by a signal there")
def test_an_interrupted_compiler_leaves_nothing_behind(tmp_path, monkeypatch):
    """Trying again with fewer options would leave a slower library in the cache for good."""
    compiler = tmp_path / "interrupted"
    compiler.write_text("#!/bin/sh\nkill -INT $$\n")
    compiler.chmod(0o700)
    monkeypatch.setenv("CXX", str(compiler))
    assert_eager_with_one_warning(rod(), tmp_path / "native", "stopped by signal 2")
    assert not files(tmp_path / "native")


def test_an_unknown_operator_is_named(tmp_path):
    assert_eager_with_one_warning(rod(modules=(Exotic(),)), tmp_path, "erfinv")


def test_a_call_that_does_not_fit_is_left_to_the_eager_plant(small, cache):
    plant, fast = small[0], CompiledPlant(small[0], background=False, cache_dir=cache)
    t, x, u, ctx = conditions(plant, 4)
    same = ctx.replace(fill_time=ctx.fill_time[:1], t_ignite=ctx.t_ignite[:1])
    with pytest.warns(RuntimeWarning, match=r"shape \(1, 1\)"):
        torch.testing.assert_close(fast(t, x, u, same), plant(t, x, u, same), rtol=0, atol=0)
    native(fast, lambda: fast(t, x, u, ctx))
    assert fast(*some_of((t, x, u, ctx), slice(0))).shape == (0, 17)


@pytest.mark.filterwarnings("ignore:the plant runs without native code")
def test_derivatives_that_only_the_plant_has_come_from_there(small, cache):
    plant, fast = small[0], CompiledPlant(small[0], background=False, cache_dir=cache)
    t, x, u, ctx = conditions(plant, 3)
    for transform in (
        lambda f: torch.func.jacrev(lambda x: f(t, x, u, ctx).sum(0))(x),
        lambda f: torch.func.jvp(lambda x: f(t, x, u, ctx), (x,), (torch.ones_like(x),))[1],
        lambda f: torch.func.vmap(lambda u: f(t, x, u, ctx))(u.expand(2, *u.shape)),
    ):
        torch.testing.assert_close(transform(fast), transform(plant), rtol=0, atol=0)
    with forward_ad.dual_level():
        tangents = [forward_ad.unpack_dual(f(t, forward_ad.make_dual(x, torch.ones_like(x)), u, ctx)).tangent for f in (fast, plant)]
    torch.testing.assert_close(*tangents, rtol=0, atol=0)

    vehicle = rod()
    vehicle.environment.g.requires_grad_()          # as when a vehicle is optimised or identified
    fast = CompiledPlant(vehicle, background=False, cache_dir=cache)
    gradients = [torch.autograd.grad(f(t, x, u, ctx).sum(), vehicle.environment.g)[0] for f in (fast, vehicle)]
    torch.testing.assert_close(*gradients, rtol=0, atol=0)


# --- slow: every subsystem, other vehicles, another compiler, other processes ---------------------------------------------


def everything(**kw):
    """All plug-ins, a fin set that is steered and canted, gusts and turbulence, rail friction."""
    spec = VehicleSpec(name="all", airbrakes=Airbrakes(area=1e-3, station=0.5), reaction_wheel=ReactionWheel(), structure=Structure(flexible=True), stages=[Stage(
        body=[NoseCone(length=0.2, diameter=0.06), BodyTube(length=0.8, diameter=0.06, material="cardboard", wall_thickness=0.001)],
        parts=[FinSet(count=4, control=FinControl(), cant_deg=1.0)],
        motors=[MotorMount(motor="Estes F15", gimbal=Gimbal(pivot=0.07, moving_mass=0.01, moving_inertia=1e-5, accel_limit_deg_s2=5e4))])])
    air = EnvironmentSpec(turbulence=Turbulence(model="von_karman", sigma=1.0), gusts=[Gust(altitude=100.0)], wind=Wind(model="power_law", speed=5.0))
    return compile_vehicle(spec, air, LaunchSpec(mode="rail", rail_friction=0.1), **kw).plant


def assert_all_the_same(plant, folder, rtol=1e-11, rtol_gradient=1e-9):
    fast = CompiledPlant(plant, background=False, cache_dir=folder)
    given = conditions(plant, 60)
    assert_same(tensors(native(fast, lambda: fast.evaluate(*given))), tensors(plant.evaluate(*given)), rtol)
    assert_same(native(fast, lambda: differentiate(fast.evaluate, plant, 30)), differentiate(plant.evaluate, plant, 30), rtol_gradient)


@pytest.mark.slow
def test_every_subsystem(tmp_path):
    assert_all_the_same(everything(), tmp_path, rtol=1e-10, rtol_gradient=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("name, mode", [("atlas", "pad"), ("calisto", "rail"), ("sparrow", "rail")])
def test_shipped_vehicles(tmp_path, name, mode):
    assert_all_the_same(shipped(name, mode=mode), tmp_path)
    for output, (ours, theirs, size) in single_precision_error(shipped(name, mode=mode), shipped(name, mode=mode), tmp_path).items():
        assert ours <= 1.5 * theirs + 2e-7 * size, output


@pytest.mark.slow
@pytest.mark.parametrize("compiler, limit", [("g++", 8.0), ("clang++", 20.0)])
def test_compilers_cope_with_a_large_program(tmp_path, monkeypatch, compiler, limit):
    """They need 3 and 6 s of CPU time. Harmless-looking details of the C++ code and of the options have made that 12 to 25 and over 60."""
    if not shutil.which(compiler):
        pytest.skip(f"needs {compiler}")
    monkeypatch.setenv("CXX", compiler)
    plant, compiling = everything(), lambda: sum(os.times()[2:4])       # s, CPU time of all subprocesses so far
    given, before = conditions(plant, 60), compiling()
    fast = CompiledPlant(plant, background=False, cache_dir=tmp_path)
    assert_same(tensors(native(fast, lambda: fast.evaluate(*given))), tensors(plant.evaluate(*given)), rtol=1e-10)
    assert compiling() - before < limit


@pytest.mark.slow
def test_a_process_that_ends_first_still_leaves_the_library_behind(tmp_path):
    script = f"""
import sys
sys.path[:0] = [{str(SIMULATION / "src")!r}, {str(SIMULATION / "tests")!r}, {str(Path(__file__).parent)!r}]
from test_compiled import CompiledPlant, rod
fast = CompiledPlant(rod(), cache_dir={str(tmp_path / "cache")!r})
print(any(library.loaded for library in fast._libraries.values()))
"""
    seen = [subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.strip() for _ in range(2)]
    assert seen == ["False", "True"], "the first process builds, the second one finds"


@pytest.mark.slow
def test_the_benchmark_shows_a_table_and_the_same_flight_twice():
    tool = [sys.executable, str(SIMULATION / "tools" / "benchmark.py"), "--batches", "2", "--seconds", "0.01", "--threads", "1", "--flights", "3"]
    shown = subprocess.run(tool, capture_output=True, text=True, check=True).stdout
    assert "cannot be used" not in shown
    speed_ups = [int(n) for n in re.findall(r"/s +(\d+)x$", shown, re.MULTILINE)]
    assert len(speed_ups) == 4 and min(speed_ups) > 3
    apogees = [float(h) for h in re.findall(r"apogee ([\d.]+) m", shown)]
    assert len(apogees) == 2 and abs(apogees[0] - apogees[1]) < 0.01 and "3 dispersed flights" in shown
