"""A trained policy as one function for other programs: ONNX or TorchScript.

::

    command, memory = policy(<signals>, memory)

It is the whole controller, from the navigation state to the nozzle, and keeps nothing to itself. Units and
axes are those of the simulator (docs/architecture.md): SI, quaternions scalar-last, ``command`` the nozzle
angles ``(dx, dy)`` in rad. Everything has one row per rocket. Call it once per control period. The
description that goes into the file says how long that is, which signals the policy reads and what the
memory holds at the start. For a policy that lights a landing motor, the first number of the memory is when to
do that, in seconds on the clock of the signal ``time``, and 1e9 as long as it is not decided.
"""

from __future__ import annotations

import copy
import io
import json
import math
import warnings
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from ..control.base import Controller, NavState, Reference
from ..control.guidance_base import Guidance
from ..learn.policy import PolicyController

#: The signals there are, with their widths. ``launch_quat`` is the attitude at launch, for the guidance.
SIGNALS = {"time": 1, "quat": 4, "omega": 3, "accel": 3, "altitude": 1, "velocity": 3, "position": 3, "launch_quat": 4}

_OPSET = 17


class PolicyGraph(nn.Module):
    """The function described above, in single precision.

    Attributes:
        signals: those the policy reads, in the order of the arguments.
    """

    def __init__(self, policy: PolicyController, guidance: Guidance):
        super().__init__()
        self.policy, self.guidance = (copy.deepcopy(m).float().requires_grad_(False) for m in (policy, guidance))
        self.signals = list(SIGNALS)
        self.signals = self._signals_read()

    def forward(self, *inputs: Tensor) -> tuple[Tensor, Tensor]:
        *given, memory = inputs
        known = dict(zip(self.signals, given, strict=True))
        state = {name: known[name] if name in known else memory.new_zeros(memory.shape[0], width) for name, width in SIGNALS.items()}
        launch_quat = state.pop("launch_quat")
        nav = NavState(**state)
        command, memory = self.policy(nav, self.guidance(nav, launch_quat), memory)
        return command[:, :2], memory

    def example(self, rows: int = 2) -> tuple[Tensor, ...]:
        """Arguments of the right shapes: rockets that stand upright."""
        upright = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(rows, 4)
        signals = [upright if name.endswith("quat") else torch.zeros(rows, SIGNALS[name]) for name in self.signals]
        return *signals, self.policy.initial_memory(rows, dtype=torch.float32)

    def _signals_read(self) -> list[str]:
        """Signals that make a difference to what comes out, which autograd knows."""
        inputs = [v.clone().requires_grad_(True) for v in self.example()]
        total = sum(v.sum() for v in self(*inputs))
        slopes = torch.autograd.grad(total, inputs[:-1], allow_unused=True)
        return [name for name, slope in zip(self.signals, slopes) if slope is not None]

    def description(self, about: Mapping[str, Any]) -> dict[str, Any]:
        """What someone who gets the file needs to know, added to what they should know ``about`` its origin."""
        facts, start = self.policy.interface.facts, self.policy.initial_memory(1)[0].tolist()
        return {**about, "period": facts.dt, "gimbal_limit": facts.gimbal_limit, "inputs": [*self.signals, "memory"], "initial_memory": start}


def write_onnx(graph: PolicyGraph, description: Mapping[str, Any]) -> bytes:
    """An ONNX model with a variable batch size and the description under 'ember' in its metadata."""
    try:
        import onnx
    except ModuleNotFoundError:
        raise ImportError("ONNX files need the packages onnx and onnxruntime: pip install 'ember-sim[deploy]'") from None

    names = [*graph.signals, "memory"]
    file = io.BytesIO()
    with warnings.catch_warnings():
        # The newer exporter would need another package, and this one says so at length.
        warnings.simplefilter("ignore")
        for operator, symbolic in _MISSING.items():
            torch.onnx.register_custom_op_symbolic(operator, symbolic, _OPSET)
        torch.onnx.export(graph, graph.example(), file, dynamo=False, opset_version=_OPSET, input_names=names, output_names=["command", "memory_out"],
                          dynamic_axes={name: {0: "rockets"} for name in (*names, "command", "memory_out")})
    model = onnx.load_from_string(file.getvalue())
    entry = model.metadata_props.add()
    entry.key, entry.value = "ember", json.dumps(description)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _searchsorted(g, edges, values, out_int32, right, side, sorter):
    """With ``right=True``, the only case here, it is the number of ``edges`` that do not lie beyond a value."""
    last = g.op("Constant", value_t=torch.tensor([-1]))
    below = g.op("GreaterOrEqual", g.op("Unsqueeze", values, last), edges)
    return g.op("ReduceSum", g.op("Cast", below, to_i=7), last, keepdims_i=0)   # 7: int64


def _sinc(g, x):
    angle = g.op("Mul", x, g.op("Constant", value_t=torch.tensor(math.pi)))
    one = g.op("Constant", value_t=torch.tensor(1.0))
    zero = g.op("Equal", angle, g.op("Constant", value_t=torch.tensor(0.0)))
    return g.op("Where", zero, one, g.op("Div", g.op("Sin", angle), g.op("Where", zero, one, angle)))


#: Operators that ONNX does not have, made of those it has.
_MISSING = {"::searchsorted": _searchsorted, "::sinc": _sinc}


def write_torchscript(graph: PolicyGraph, description: Mapping[str, Any]) -> bytes:
    """A TorchScript module, with the description in the extra file 'ember.json'."""
    trace, save, _ = _torchscript()
    file = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # about TorchScript being deprecated, and about loops over things of fixed size
        save(trace(graph, graph.example(), check_trace=False), file, _extra_files={"ember.json": json.dumps(description)})
    return file.getvalue()


def _torchscript():
    """``torch.jit.trace``, ``save`` and ``load``. PyTorch has stopped to offer them under these names, but still has them."""
    try:
        from torch.jit._serialization import load, save
        from torch.jit._trace import trace
    except ImportError:
        raise ImportError(f"PyTorch {torch.__version__} has no TorchScript any more; export the policy as 'onnx' instead") from None
    return trace, save, load


class GraphController(Controller):
    """An exported file as a controller again, to compare it with the original."""

    def __init__(self, graph: PolicyGraph, data: bytes, target: str):
        """``target`` is 'onnx' or 'torchscript'."""
        super().__init__()
        self.signals, self.memory_size, self.dt = graph.signals, graph.policy.memory_size, graph.policy.dt
        self.call = _onnx_session(data) if target == "onnx" else _script_module(data)
        self.launch_quat: Tensor | None = None

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        if self.launch_quat is None:
            self.launch_quat = nav.quat
        state = {**nav.__dict__, "launch_quat": self.launch_quat}
        command, after = self.call([*(state[name].float() for name in self.signals), memory.float()])
        return command.to(memory), after.to(memory)


def _onnx_session(data: bytes):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    names = [v.name for v in session.get_inputs()]
    return lambda inputs: [torch.as_tensor(np.array(v)) for v in session.run(None, dict(zip(names, (v.numpy() for v in inputs), strict=True)))]


def _script_module(data: bytes):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module = _torchscript()[2](io.BytesIO(data))
    return lambda inputs: module(*inputs)
