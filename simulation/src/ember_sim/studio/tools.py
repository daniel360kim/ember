"""Optional software: what is installed, and how to get what is not."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any, Callable

from ..deploy.native import find_compiler


@dataclass(frozen=True)
class Tool:
    name: str
    purpose: str
    hint: str                          # how to install it
    modules: tuple[str, ...] = ()      # all of these must be importable
    programs: tuple[str, ...] = ()     # any of these must be on the PATH
    search: Callable[[], bool] = lambda: True   # looks for what is kept elsewhere

    @property
    def found(self) -> bool:
        modules = all(find_spec(m) is not None for m in self.modules)
        return modules and (not self.programs or any(shutil.which(p) for p in self.programs)) and self.search()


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
    Tool("compiler", "fast flights, and flying the firmware's own controller", "install g++ or clang++", search=lambda: find_compiler() is not None),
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
