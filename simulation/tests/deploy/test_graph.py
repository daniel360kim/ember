"""ONNX and TorchScript: the same function, for programs that know nothing of this one."""

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch
from deploy.policies import F64, START, exported, guidance, policy_of

from ember_sim.control.base import NavState
from ember_sim.deploy.graph import GraphController, PolicyGraph, write_onnx, write_torchscript
from ember_sim.deploy.parity import compare, random_recording
from ember_sim.dynamics.interfaces import NEVER
from ember_sim.learn.policy import ActorNet, LandingBurn, PolicyController, PolicyInterface
from ember_sim.spec import PolicyNetSpec

WRITERS = {"onnx": write_onnx, "torchscript": write_torchscript}


def written(policy, course, target: str) -> tuple[PolicyGraph, bytes, GraphController]:
    if target == "onnx":
        pytest.importorskip("onnxruntime")
    graph = PolicyGraph(policy, course)
    data = WRITERS[target](graph, graph.description({"vehicle": "Atlas"}))
    return graph, data, GraphController(graph, data, target)


@pytest.mark.parametrize("target", WRITERS)
@pytest.mark.parametrize("kind", ["gru-rate", "relu-torque", "elu-lqr"])
def test_graph_computes_the_same_for_any_number_of_rockets(kind, target):
    """Among them a lookup in uneven steps and a sinc, which ONNX does not have."""
    policy, course, _ = exported(kind)
    _, _, loaded = written(policy, course, target)
    difference = compare(policy, loaded, random_recording(rows=37, ticks=20), course, limit=policy.interface.facts.gimbal_limit, start_time=START)
    assert difference.command_deg > 0.5 and difference.largest_deg < 1e-3


@pytest.mark.parametrize("target", WRITERS)
def test_a_landing_policy_says_when_to_light_its_motor(target):
    """There is no C++ for these, so this is their way to another computer."""
    speeds = tuple(np.linspace(0.0, 20.0, 30)) + (20.1,)
    base = policy_of(PolicyNetSpec())
    facts = replace(base.interface.facts, landing=LandingBurn(speeds, tuple(v * v / 20.0 for v in speeds), 0.4, authority=0.2))
    interface = PolicyInterface(PolicyNetSpec(hidden=[8], observations=["attitude_error", "velocity", "position", "burn_fraction"]), facts)
    policy = PolicyController(ActorNet(interface.spec, interface.obs_dim, interface.act_dim), interface).double().requires_grad_(False)
    graph, _, loaded = written(policy, guidance("vertical"), target)
    assert graph.signals == ["time", "quat", "altitude", "velocity", "position"]
    ours, theirs = policy.initial_memory(1, dtype=F64), torch.tensor([graph.description({})["initial_memory"]], dtype=F64)
    assert float(theirs[0, 0]) == NEVER
    zero, upright = torch.zeros(1, 3, dtype=F64), torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64)
    for k in range(150):
        t = 0.01 * k
        falling = torch.tensor([[0.0, 0.0, -5.0 - 9.8 * t]], dtype=F64)
        nav = NavState(zero[:, :1] + t, upright, zero, zero, zero[:, :1] + 15 - 5 * t - 4.9 * t * t, falling, zero + 1.0)
        (u, ours), (v, theirs) = policy(nav, guidance("vertical")(nav, upright), ours), loaded(nav, None, theirs)
        np.testing.assert_allclose(v, u, atol=1e-6)
    assert 0.1 < float(ours[0, 0]) < 1.5
    np.testing.assert_allclose(theirs[0, 0], ours[0, 0], atol=1e-4)


def test_the_file_describes_itself():
    onnx = pytest.importorskip("onnx")
    policy, course, _ = exported("relu-torque")
    graph, data, _ = written(policy, course, "onnx")
    model = onnx.load_from_string(data)
    about = json.loads(next(p.value for p in model.metadata_props if p.key == "ember"))
    assert about["vehicle"] == "Atlas" and about["period"] == 0.01 and about["gimbal_limit"] == pytest.approx(np.radians(5))
    assert about["inputs"] == ["time", "quat", "omega", "launch_quat", "memory"] == [i.name for i in model.graph.input]
    assert about["initial_memory"] == [0.0] * policy.memory_size
    assert [i.type.tensor_type.shape.dim[0].dim_param for i in model.graph.input] == ["rockets"] * 5


@pytest.mark.slow
def test_torchscript_needs_nothing_but_torch(tmp_path):
    policy, course, _ = exported("elu-lqr")
    graph, data, loaded = written(policy, course, "torchscript")
    (tmp_path / "policy.pt").write_bytes(data)
    inputs = [v + 0.1 for v in graph.example(3)]
    torch.save(inputs, tmp_path / "inputs.pt")
    code = ("import sys, json, torch; from torch.jit._serialization import load; about = {'ember.json': ''}; policy = load('policy.pt', _extra_files=about); "
            "command, _ = policy(*torch.load('inputs.pt')); assert 'ember_sim' not in sys.modules; "
            "print(json.dumps([command.tolist(), json.loads(about['ember.json'])['period']]))")
    run = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    command, period = json.loads(run.stdout)
    np.testing.assert_allclose(command, graph(*inputs)[0], atol=1e-6)
    assert period == 0.01 and np.abs(command).max() > 0


def test_missing_packages_are_named(monkeypatch):
    policy, course, _ = exported("relu-torque")
    graph = PolicyGraph(policy, course)
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(ImportError, match="ember-sim\\[deploy\\]"):
        write_onnx(graph, {})
    monkeypatch.setitem(sys.modules, "torch.jit._trace", None)
    with pytest.raises(ImportError, match="as 'onnx' instead"):
        write_torchscript(graph, {})
