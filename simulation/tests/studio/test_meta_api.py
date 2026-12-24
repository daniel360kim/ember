import os
import sys
from pathlib import Path

from ember_sim.core.param_defs import PARAMS
from ember_sim.jobs import JOBS
from ember_sim.sim.result import CHANNELS
from ember_sim.studio import tools


def test_meta(client, workspace):
    meta = client.get("/api/meta").json()
    assert meta["workspace"] == str(workspace.root) and meta["runs"] == str(workspace.root / "runs")
    assert meta["torch"][0].isdigit() and meta["devices"][-1] == "cpu"
    assert {"cad", "su2", "compiler", "onnx", "gymnasium"} <= set(meta["tools"])
    assert all(isinstance(v, bool) for v in meta["tools"].values())


def test_schemas_describe_every_document_with_its_defaults(client):
    schemas = client.get("/api/schemas").json()
    assert set(schemas) == {"vehicle", "mission", "training", "aero", "evaluate", "tune", "calibrate", "optimize"}
    training = schemas["training"]["properties"]
    assert training["num_envs"]["default"] == 256
    assert training["algorithm"]["default"]["type"] == "bptt"
    assert schemas["evaluate"]["properties"]["launch"]["default"]["mode"] == "pad"  # computed by a function
    length = schemas["vehicle"]["$defs"]["BodyTube"]["properties"]["length"]
    assert length["unit"] == "m" and length["display_unit"] == "mm" and length["description"] == "Length"


def test_registries(client):
    assert list(client.get("/api/channels").json()) == list(CHANNELS)
    assert client.get("/api/channels").json()["tilt"]["display_unit"] == "deg"
    assert [p["name"] for p in client.get("/api/parameters").json()] == [p.name for p in PARAMS]
    materials = client.get("/api/materials").json()
    assert {"name": "pla", "density": 1240.0, "youngs_modulus": 3.3e9} in materials["materials"]
    assert {"name": "mirror", "roughness": 0.0} in materials["finishes"]


def test_every_job_has_a_document(client):
    assert len(client.get("/api/schemas").json()) == len(JOBS) + 1


def test_modules_are_looked_for():
    assert tools.Tool("x", "", "", modules=("json",)).found and not tools.Tool("x", "", "", modules=("json", "no_such_module")).found


def test_the_compiler_is_the_one_that_flights_are_compiled_with(monkeypatch, tmp_path):
    compiler = next(t for t in tools.TOOLS if t.name == "compiler")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CXX", "")
    assert not compiler.found
    monkeypatch.setenv("CXX", f'"{Path(sys.executable).as_posix()}" --some-option')
    assert compiler.found


def test_su2_is_found_where_a_run_would_find_it(monkeypatch, tmp_path):
    su2 = next(t for t in tools.TOOLS if t.name == "su2")
    monkeypatch.setenv("EMBER_SU2", str(tmp_path))
    assert not su2.found
    program = tmp_path / "bin" / ("SU2_CFD.exe" if os.name == "nt" else "SU2_CFD")
    program.parent.mkdir()
    program.touch(mode=0o755)
    assert su2.found
