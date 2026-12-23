"""Optional software: what is installed, and how to get what is not."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any


@dataclass(frozen=True)
class Tool:
    name: str
    purpose: str
    hint: str                          # how to install it
    modules: tuple[str, ...] = ()      # all of these must be importable
    programs: tuple[str, ...] = ()     # any of these must be on the PATH

    @property
    def found(self) -> bool:
        modules = all(find_spec(m) is not None for m in self.modules)
        return modules and (not self.programs or any(shutil.which(p) for p in self.programs))


TOOLS = (
    Tool("cad", "STEP, STL and OBJ vehicles", "pip install 'ember-sim[cad]'", modules=("OCP", "trimesh", "manifold3d")),
    Tool("gmsh", "meshes for SU2", "pip install 'ember-sim[cfd]'", modules=("gmsh",)),
    Tool("su2", "RANS flow solutions", "download from https://su2code.github.io and add its bin folder to the PATH", programs=("SU2_CFD",)),
    Tool("compiler", "flying the firmware's own controller", "install g++ or clang++", programs=("c++", "g++", "clang++")),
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
