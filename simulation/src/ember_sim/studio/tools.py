"""Optional software: what is installed, and how to get what is not."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from typing import Any, Callable

from ..deploy.native import find_compiler


@dataclass(frozen=True)
class Tool:
    name: str
    purpose: str
    hint: str                          # how to install it
    modules: tuple[str, ...] = ()      # all of these must be importable
    search: Callable[[], bool] = lambda: True   # looks for what is no module

    @property
    def found(self) -> bool:
        return all(find_spec(m) is not None for m in self.modules) and self.search()


def _find_su2() -> bool:
    """SU2 tends to have a conda environment of its own, so it is not on the PATH."""
    try:
        from ..aero.su2 import Su2NotFound, find_su2
    except ImportError:  # there is no torch, and nothing would run anyway
        return False
    try:
        find_su2()
    except Su2NotFound:
        return False
    return True


TOOLS = (
    Tool("cad", "STEP, STL and OBJ vehicles", "pip install 'ember-sim[cad]'", modules=("OCP", "trimesh", "manifold3d")),
    Tool("gmsh", "meshes for SU2", "pip install 'ember-sim[cfd]'", modules=("gmsh",)),
    Tool("su2", "RANS flow solutions", "conda create -n su2 -c conda-forge su2", search=_find_su2),
    Tool("compiler", "flights and trainings many times faster, and the firmware's own controller", "install g++ or clang++", search=lambda: find_compiler() is not None),
    Tool("onnx", "policy export to ONNX", "pip install 'ember-sim[deploy]'", modules=("onnx", "onnxruntime")),
    Tool("gymnasium", "training with outside RL libraries", "pip install 'ember-sim[gym]'", modules=("gymnasium",)),
)


def torch_info() -> dict[str, Any]:
    """Version and devices, best first. Imports torch, which takes a few seconds."""
    import torch

    gpus = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if torch.backends.mps.is_available():
        gpus.append("mps")
    return {"version": torch.__version__, "devices": [*gpus, "cpu"]}


def native_code() -> str:
    """Whether the compiled physics of an example rocket work, and how much faster it gets to its highest point with them. The first time,
    compiling takes some ten seconds."""
    import torch

    from ..core.params import EpisodeParams
    from ..dynamics.compiled import CompiledPlant
    from ..sim.mission import simulator_for
    from ..sim.vehicle import compile_vehicle
    from ..spec import BodyTube, FinSet, MissionSpec, MotorMount, NoseCone, SimulationSpec, Stage, VehicleSpec

    rocket = VehicleSpec(name="example", stages=[Stage(
        body=[NoseCone(length=0.15, diameter=0.076), BodyTube(length=0.8, diameter=0.076)], parts=[FinSet()], motors=[MotorMount(motor="Estes F15")],
    )])
    mission, nominal = MissionSpec(vehicle=rocket, simulation=SimulationSpec(stop="apogee")), EpisodeParams.nominal(1, dtype=torch.float64)
    vehicle = compile_vehicle(mission.vehicle, mission.environment, mission.launch)

    def seconds(rhs: Callable | None) -> float:
        """Processor time of the second flight. The first one loads what flights need."""
        simulator = simulator_for(mission, vehicle, rhs=rhs)
        simulator.fly(nominal)
        start = time.process_time()
        simulator.fly(nominal)
        return time.process_time() - start

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        native = seconds(partial(CompiledPlant, background=False))
    if problems := [str(w.message) for w in said if issubclass(w.category, RuntimeWarning)]:
        return f"does not work: {problems[0]}"
    return f"works, and makes the flight of an example rocket {seconds(None) / native:.1f} times as fast"
