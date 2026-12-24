"""How fast a vehicle is simulated, eagerly and in native code.

::

    python tools/benchmark.py                                   # the Atlas, on every device there is
    python tools/benchmark.py configs/vehicles/sparrow.yaml --threads 8 --batches 512 4096

Throughput counts rockets, not calls. "With gradient" adds the backward pass to the state and the
command. On the CPU, compiled means ``dynamics.compiled``; on other devices it is what training uses
there, ``torch.compile``. Other programs running at the same time show up in the numbers, although
the best of several rounds is taken.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ember_sim.core.params import EpisodeParams  # noqa: E402
from ember_sim.core.state import S  # noqa: E402
from ember_sim.dynamics.compiled import CompiledPlant  # noqa: E402
from ember_sim.dynamics.interfaces import EpisodeContext  # noqa: E402
from ember_sim.dynamics.plant import Plant  # noqa: E402
from ember_sim.io.v1_yaml import load_vehicle  # noqa: E402
from ember_sim.learn.env import Dynamics, GraphDynamics  # noqa: E402
from ember_sim.sim.dispersion import sample_dispersions  # noqa: E402
from ember_sim.sim.flight import FlightSimulator  # noqa: E402
from ember_sim.sim.mission import build_simulator  # noqa: E402
from ember_sim.sim.vehicle import compile_vehicle  # noqa: E402
from ember_sim.spec import DispersionSpec, EnvironmentSpec, LaunchSpec, MissionSpec, Turbulence, VehicleSpec  # noqa: E402
from ember_sim.spec.control import PidSpec  # noqa: E402

CPU = torch.device("cpu")


def devices(dtype: torch.dtype) -> Iterator[torch.device]:
    yield CPU
    if torch.cuda.is_available():
        yield from (torch.device("cuda", k) for k in range(torch.cuda.device_count()))
    if torch.backends.mps.is_available() and dtype == torch.float32:       # the only precision it has
        yield torch.device("mps")


def in_flight(plant: Plant, rockets: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, EpisodeContext]:
    """Slightly different rockets one second into the burn, on their way up."""
    generator = torch.Generator().manual_seed(0)
    noise = lambda size: torch.randn(rockets, size, generator=generator, dtype=torch.float64)  # noqa: E731
    x = plant.layout.zeros(rockets, dtype=torch.float64)
    x[:, S.POS] = 5.0 * noise(3) + x.new_tensor([0.0, 0.0, 50.0])
    x[:, S.VEL] = noise(3) + x.new_tensor([0.0, 0.0, 20.0])
    x[:, S.QUAT] = torch.nn.functional.normalize(x[:, S.QUAT] + 0.05 * noise(4), dim=-1)
    x[:, S.OMEGA] = 0.2 * noise(3)
    place = dict(device=device, dtype=dtype)
    ctx = plant.context(EpisodeParams.nominal(rockets, **place), ignite=True)
    return torch.ones(rockets, 1, **place), x.to(**place), (0.02 * noise(plant.controls.dim)).to(**place), ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))


def seconds_per_call(call: Callable[[], Any], device: torch.device, budget: float) -> float:
    """Shortest time of a call, of as many as fit the time budget, but at least one."""
    def finish() -> None:
        if device.type != "cpu":
            getattr(torch, device.type).synchronize()

    best, end = math.inf, time.perf_counter() + budget
    while best == math.inf or time.perf_counter() < end:
        finish()
        start = time.perf_counter()
        call()
        finish()
        best = min(best, time.perf_counter() - start)
    return best


def work(dynamics: Any, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> list[tuple[str, Callable[[], Any]]]:
    """The calls that are timed, each with its label in the table."""
    def backward(function: Callable[[Tensor, Tensor], Tensor]) -> Callable[[], Any]:
        inputs, seed = (x.clone().requires_grad_(), u.clone().requires_grad_()), torch.randn_like(x)
        return lambda: torch.autograd.grad(function(*inputs), inputs, seed, allow_unused=True)      # not every rocket is steered

    @torch.no_grad()
    def evaluation() -> Any:
        return dynamics.evaluate(t, x, u, ctx)

    @torch.no_grad()
    def step() -> Any:
        return dynamics.step(t, x, u, ctx, 0.01)

    return [
        ("evaluation", evaluation), ("  with gradient", backward(lambda x, u: dynamics.evaluate(t, x, u, ctx).xdot)),
        ("RK4 step", step), ("  with gradient", backward(lambda x, u: dynamics.step(t, x, u, ctx, 0.01))),
    ]


def rate(value: float) -> str:
    for factor, unit in ((1e6, "M"), (1e3, "k")):
        if value >= factor:
            return f"{value / factor:.3g} {unit}/s"
    return f"{value:.3g} /s"


def native_code(plant: Plant, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> CompiledPlant:
    """Everything a training run needs, first built and then looked up again as a later process would do it."""
    for what in ("built", "found in the cache"):
        start = time.perf_counter()
        fast = CompiledPlant(plant, background=False)
        value = time.perf_counter() - start
        fast.step(t, x.clone().requires_grad_(), u, ctx, 0.01)
        ready = fast.wait(gradient=True)
        print(f"native code {what} in {value:.2f} s, with gradients and RK4 steps in {time.perf_counter() - start:.2f} s" + ("" if ready else ", but it cannot be used"))
    return fast


def throughput(plant: Plant, device: torch.device, dtype: torch.dtype, batches: list[int], budget: float) -> None:
    plant = plant.to(device=device, dtype=dtype)
    fast = native_code(plant, *in_flight(plant, 2, device, dtype)) if device == CPU else None
    print(f"{'rockets':>8}  {'':18}{'eager':>12}{'compiled':>12}{'speed-up':>10}")
    for rockets in batches:
        given = in_flight(plant, rockets, device, dtype)
        eager, compiled = work(Dynamics(plant), *given), work(fast or GraphDynamics(plant, rockets, lights_motor=False), *given)
        for _, call in compiled:
            call()          # not on the clock: torch.compile builds its code now
        for k, ((name, slow), (_, quick)) in enumerate(zip(eager, compiled)):
            before, after = (rockets / seconds_per_call(call, device, budget) for call in (slow, quick))
            print(f"{rockets if k == 0 else '':>8}  {name:18}{rate(before):>12}{rate(after):>12}{after / before:>9.0f}x", flush=True)


def flights(vehicle: VehicleSpec, folder: Path, batch: int) -> None:
    """One nominal flight in still air, and a batch of dispersed ones in gusts, under the default PID controller if there is a gimbal."""
    steered = any(mount.gimbal is not None for stage in vehicle.stages for mount in stage.motors)
    calm = MissionSpec(vehicle=vehicle, launch=LaunchSpec(mode="pad" if steered else "rail"), **({"controller": PidSpec()} if steered else {}))
    gusty = calm.model_copy(update={"environment": EnvironmentSpec(turbulence=Turbulence(model="dryden", intensity=0.1))})
    native = partial(CompiledPlant, background=False)

    def simulator(mission: MissionSpec, rhs: Any) -> FlightSimulator:
        sim = build_simulator(mission, base_dir=folder, native=False)
        return FlightSimulator(sim.vehicle, sim.settings, sim.launch, sim.loop, rhs=rhs)

    print("\none flight, float64")
    nominal = EpisodeParams.nominal(1, dtype=torch.float64)
    for name, rhs, budget in (("compiled", native, 1.0), ("eager", None, 0.0)):
        sim, flown = simulator(calm, rhs), []
        if rhs is not None:
            sim.fly(nominal)        # not on the clock: it waits for the code
        seconds = seconds_per_call(lambda: flown.append(sim.fly(nominal)[0]), CPU, budget)  # noqa: B023
        summary = flown[-1].summary
        print(f"  {name:10}{seconds:7.3f} s   apogee {summary['apogee']:.3f} m, {summary['flight_time']:.3f} s in the air", flush=True)
    sim, ep = simulator(gusty, native), sample_dispersions(DispersionSpec.typical(), batch, 0, dtype=torch.float64)
    sim.fly(nominal)
    seconds = seconds_per_call(lambda: sim.fly(ep), CPU, 1.0)
    print(f"\n{batch} dispersed flights in gusts, float64\n  compiled  {seconds:7.3f} s   {1e3 * seconds / batch:.1f} ms each", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("vehicle", nargs="?", type=Path, default=ROOT / "configs" / "vehicles" / "atlas.yaml", help="vehicle file (default: the Atlas)")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 64, 1024, 8192], metavar="N", help="rockets at once")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32", help="precision of the throughput table (default: float32, as in training)")
    parser.add_argument("--threads", type=int, help="CPU threads (default: what torch chooses)")
    parser.add_argument("--seconds", type=float, default=0.5, help="time spent on each number (default: 0.5)")
    parser.add_argument("--flights", type=int, default=256, metavar="N", help="whole flights in the batch at the end (default: 256)")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    vehicle, folder, dtype = load_vehicle(args.vehicle), args.vehicle.resolve().parent, getattr(torch, args.dtype)
    plant = compile_vehicle(vehicle, launch=LaunchSpec(mode="pad"), base_dir=folder).plant
    with tempfile.TemporaryDirectory() as empty:
        os.environ["XDG_CACHE_HOME"] = empty        # where native code is kept, to see what the first use costs
        for device in devices(dtype):
            print(f"\n{vehicle.name}, {args.dtype}, {device}" + (f", {torch.get_num_threads()} threads" if device == CPU else ""))
            throughput(plant, device, dtype, args.batches, args.seconds)
        flights(vehicle, folder, args.flights)


if __name__ == "__main__":
    main()
