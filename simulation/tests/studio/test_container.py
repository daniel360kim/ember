import json
import struct

import numpy as np
import pytest

from ember_sim.aero.solution import FieldSlice, FlowSolution
from ember_sim.geometry.model import TriMesh
from ember_sim.runs import Snapshot
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.studio import container


def test_layout_is_the_documented_one():
    message = container.encode({"title": "häß"}, {"a": np.arange(3, dtype=np.uint8), "b": np.array([[1.5, -2.0]])})
    assert message[:4] == b"EMB1"
    (length,) = struct.unpack("<I", message[4:8])
    header = json.loads(message[8 : 8 + length].decode("utf-8"))
    start = 8 + length
    assert header == {
        "title": "häß",
        "arrays": {"a": {"dtype": "u1", "shape": [3], "offset": 0}, "b": {"dtype": "f8", "shape": [1, 2], "offset": 8}},
    }
    assert start % 8 == 0
    assert message[start : start + 3] == b"\0\1\2"
    assert struct.unpack("<2d", message[start + 8 : start + 24]) == (1.5, -2.0)
    assert len(message) == start + 24


@pytest.mark.parametrize("title", ["", "x", "xx", "xxx", "xxxx", "xxxxx", "é", "xxxxxxx"])
def test_round_trip_keeps_every_offset_aligned(title):
    arrays = {
        "scalar": np.array(3, np.int32), "empty": np.zeros((0, 3), np.float32), "bytes": np.arange(5, dtype=np.uint8),
        "ints": np.arange(6, dtype=np.uint32).reshape(3, 2), "big endian": np.arange(3, dtype=">f4"),
        "columns first": np.asfortranarray(np.arange(6.0).reshape(2, 3)), "every other": np.arange(10, dtype=np.float32)[::2],
    }
    message = container.encode({"title": title}, arrays)
    header, back = container.decode(message)
    assert header == {"title": title} and list(back) == list(arrays)
    for name, a in arrays.items():
        np.testing.assert_array_equal(back[name], a)
        assert (back[name].ctypes.data - np.frombuffer(message, np.uint8).ctypes.data) % 8 == 0


def test_rejects_types_the_browser_has_no_array_for():
    with pytest.raises(TypeError, match="'n' has dtype int64"):
        container.encode({}, {"n": np.arange(3)})
    with pytest.raises(ValueError, match="EMB1"):
        container.decode(b"GIF89a.........")


def test_header_is_strict_json():
    header, _ = container.decode(container.encode({"worst": float("nan"), "n": np.int64(3), "v": np.arange(2.0)}, {}))
    assert header == {"worst": None, "n": 3, "v": [0.0, 1.0]}


def test_flight():
    flight = Flight(
        np.array([0.0, 0.1]), {"altitude": np.array([0.0, 5.0]), "velocity": np.zeros((2, 3))},
        [FlightEvent("liftoff", 0.0, 0.0, 0.0)], {"apogee": 5.0}, {"thrust_scale": 1.02}, ["short"],
    )
    header, arrays = container.decode(container.flight_message(flight))
    assert header["events"][0]["name"] == "liftoff" and header["summary"] == {"apogee": 5.0}
    assert header["parameters"] == {"thrust_scale": 1.02} and header["warnings"] == ["short"]
    assert arrays["velocity"].shape == (2, 3) and arrays["altitude"].dtype == np.float32
    header, arrays = container.decode(container.flight_message(flight, ["altitude", "not recorded"]))
    assert set(arrays) == {"time", "altitude"} and header["channels"] == ["altitude", "velocity"]


def test_snapshot():
    t, n = 4, 2
    snapshot = Snapshot(np.arange(t) * 0.1, np.ones((t, n, 3)), np.ones((t, n, 4)), np.zeros((t, n, 2)), np.ones((t, n)),
                        np.ones((t, n), bool), np.array([0, 1]), {"tilt": np.full((t, n), 0.5)}, {"iteration": 20})
    header, arrays = container.decode(container.snapshot_message(snapshot))
    assert header == {"iteration": 20}
    assert set(arrays) == {"time", "position", "quaternion", "gimbal", "thrust", "alive", "outcome", "c_tilt"}
    assert arrays["position"].shape == (t, n, 3) and arrays["alive"].dtype == np.uint8 and arrays["c_tilt"][0, 0] == 0.5


def test_meshes():
    tri = TriMesh(np.eye(3), np.array([[0, 1, 2]]))
    header, arrays = container.decode(container.mesh_message({"nose": tri, "tube": tri}, {"nose": {"type": "nose_cone", "internal": False}}))
    assert header["components"] == [{"name": "nose", "type": "nose_cone", "internal": False}, {"name": "tube"}]
    assert list(arrays) == ["v0", "f0", "v1", "f1"] and arrays["f1"].dtype == np.uint32


def test_flow_solution(monkeypatch):
    j, i = np.mgrid[0:6, 0:10]
    plane = FieldSlice("y = 0", np.array([1.0, 0.0, 0.0]), np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.0, 0.2]),
                       {"mach": 1.0 * i, "velocity": np.stack([i, j, i], -1).astype(float)})
    flow = FlowSolution("euler", 0.8, 0.05, 0.4, 0.3, 1.0, mesh=TriMesh(np.eye(3), np.array([[0, 1, 2]]), {"nose": (0, 1)}),
                        cp=np.array([0.5]), slices=[plane], history={"residual": np.array([1.0, 0.1])}, info={"seconds": 3.0})
    header, arrays = container.decode(container.flow_message(flow))
    assert header["source"] == "euler" and header["groups"] == {"nose": [0, 1]} and header["history"] == ["residual"]
    assert set(arrays) == {"mesh_v", "mesh_f", "cp", "s0_mach", "s0_velocity", "h_residual"}
    assert arrays["s0_mach"].shape == (6, 10) and header["slices"][0]["stride"] == 1

    # A slice with too many points is thinned; what is left still sits where it was computed.
    monkeypatch.setattr(container, "MAX_SLICE_POINTS", 15)
    header, arrays = container.decode(container.flow_message(flow))
    s = header["slices"][0]
    assert s["stride"] == 2 and arrays["s0_velocity"].shape == (3, 5, 3)
    np.testing.assert_allclose(np.add(s["origin"], np.multiply(2, s["du"])), [1.4, 0.0, 0.0])
    assert arrays["s0_mach"][0, 2] == 4.0
