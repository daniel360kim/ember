"""Simulators for one mission after another, as while somebody turns the wind or the gains of a controller.

To compile a vehicle takes longer than to fly it, and most of it does not depend on what is turned.
So these are kept and used again:

    geometry, motors, masses, aerodynamics   as long as the vehicle and the files it refers to stay the same
    the plant and its native code            and the air, the launch and the physics do, too

Previews and the trial flights of the Control page take turns with them. For one thing, simulators
share their parts. For another, this keeps flights in passing to one core.
"""

from __future__ import annotations

import hashlib
import pickle
import threading
from contextlib import contextmanager, suppress
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator

from ..core.memo import Memo
from ..spec import MissionSpec, MotorFile, VehicleSpec

if TYPE_CHECKING:
    from ..dynamics.compiled import CompiledPlant
    from ..dynamics.plant import Plant
    from ..sim.flight import FlightSimulator
    from ..sim.vehicle import Vehicle

_vehicles: Memo["Vehicle"] = Memo(4)
_plants: Memo[tuple["Vehicle", Callable[["Plant"], "CompiledPlant"]]] = Memo(8)
_turn = threading.Lock()


@contextmanager
def simulator(mission: MissionSpec) -> Iterator["FlightSimulator"]:
    """What ``sim.mission.build_simulator`` returns for a mission with its vehicle inline. Nobody else gets one in the meantime.

    Native code is waited for, if it has to be built, instead of flying without it meanwhile. That
    keeps to one core, and the result is the same every time.
    """
    with _turn:
        yield _build(mission)


def _build(mission: MissionSpec) -> "FlightSimulator":
    import torch

    from ..dynamics.compiled import CompiledPlant
    from ..sim.mission import build_simulator, needs_computer, simulator_for
    from ..sim.vehicle import compile_vehicle, relocate

    s = mission.simulation
    if s.device not in (None, "cpu"):
        return build_simulator(mission)
    precision, computer = getattr(torch, s.dtype), needs_computer(mission)
    name = f"{vehicle_key(mission.vehicle)} {s.dtype} {computer}"

    def plant() -> tuple["Vehicle", Callable[["Plant"], "CompiledPlant"]]:
        vehicle = _vehicles.get(name, lambda: compile_vehicle(mission.vehicle, computer=computer).to(dtype=precision))
        moved = relocate(vehicle, mission.environment, mission.launch, physics=s.physics).to(dtype=precision)
        return moved, lru_cache(maxsize=None)(partial(CompiledPlant, background=False))     # each of its plants is translated once

    vehicle, native = _plants.get("\n".join([name, *(part.model_dump_json() for part in (mission.environment, mission.launch, s.physics))]), plant)
    return simulator_for(mission, vehicle, rhs=native)


def vehicle_key(vehicle: VehicleSpec) -> str:
    """Changes with everything that a vehicle depends on, the contents of its files included."""
    from ..propulsion import resolve_motor

    motors = [resolve_motor(m.motor) for stage in vehicle.stages for m in stage.motors if isinstance(m.motor, (str, MotorFile))]
    files = [stage.cad.file for stage in vehicle.stages if stage.cad] + [vehicle.aero.database] * (vehicle.aero.database is not None)
    versions = []
    for file in files:
        with suppress(OSError):  # compiling will say what is wrong with it
            state = Path(file).stat()
            versions.append((state.st_mtime_ns, state.st_size))
    return hashlib.sha256(pickle.dumps((vehicle.model_dump_json(), motors, versions))).hexdigest()
