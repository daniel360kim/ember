"""Flights in passing: the same as those of a run, without one, and never in anybody's way."""

import contextlib
import copy
import http.client
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest
from studio_support import serving, until

from ember_sim.core.memo import Memo
from ember_sim.dynamics import compiled
from ember_sim.runs import RunStore
from ember_sim.sim import vehicle as vehicle_module
from ember_sim.sim.mission import run_mission
from ember_sim.spec import MissionSpec, VehicleSpec
from ember_sim.studio import container, preview, simulators

ENG = """F1 29 114 6 0.06 0.1 Test
   0.0 {thrust}
   1.0 {thrust}
   1.1 0
;"""


@pytest.fixture(autouse=True)
def parts(monkeypatch):
    """What is made for previews, in order: "vehicle" when one is compiled, "plant" when one is translated. Nothing is kept from other tests,
    and no native code is built, which would take longer than these flights."""
    made = []
    compile_vehicle = vehicle_module.compile_vehicle
    monkeypatch.setattr(vehicle_module, "compile_vehicle", lambda *a, **kw: made.append("vehicle") or compile_vehicle(*a, **kw))
    monkeypatch.setattr(compiled, "CompiledPlant", lambda plant, **_: made.append("plant") or plant)
    monkeypatch.setattr(simulators, "_vehicles", Memo(4))
    monkeypatch.setattr(simulators, "_plants", Memo(8))
    return made


@pytest.fixture
def mission(vehicle):
    """The first instants of a flight, steered at a leisurely pace, because every evaluation of the plant takes milliseconds here."""
    vehicle["stages"][0]["motors"][0]["gimbal"] = {"pivot": 0.07}
    vehicle["avionics"] = {"control_rate": 10.0}
    return {
        "name": "hop", "vehicle": vehicle, "launch": {"mode": "rail", "rail_length": 0.1}, "controller": {"type": "pid"}, "estimator": {"type": "mahony"},
        "environment": {"wind": {"model": "constant", "speed": 3.0}}, "simulation": {"stop": "time", "t_max": 0.4, "output_rate": 100, "rtol": 1e-3}, "seed": 5,
    }


def changed(mission, path, value):
    mission = copy.deepcopy(mission)
    *folders, name = path.split(".")
    node = mission
    for folder in folders:
        node = node[int(folder) if isinstance(node, list) else folder]
    node[name] = value
    return mission


def fly(client, mission):
    r = client.post("/api/preview", json=mission)
    assert r.status_code == 200, r.text
    return container.decode(r.content)


def test_a_preview_is_the_first_flight_of_a_run(client, workspace, mission):
    header, arrays = fly(client, {**mission, "flights": 3, "dispersions": {"parameters": {"thrust_scale": {"low": 0.8, "high": 1.2}}}})
    flight = run_mission(MissionSpec.model_validate(mission)).nominal
    known = {k: v for k, v in flight.summary.items() if np.isfinite(v)}
    assert {k: v for k, v in header["summary"].items() if v is not None} == known and known["rail_exit_speed"] > 1.0
    assert [e["name"] for e in header["events"]] == [e.name for e in flight.events] and "rail_exit" in [e.name for e in flight.events]
    assert set(arrays) == {"time", "position", "speed", "tilt"} == {"time", *header["channels"]}
    for name in header["channels"]:
        np.testing.assert_array_equal(arrays[name], np.asarray(flight.data[name], np.float32))
    assert not (workspace.root / "runs").exists(), "nothing is written"


def test_what_is_known_of_the_rocket_counts_in_its_preview(client, mission):
    """A correction applies to every flight of a batch, the nominal one included. What only varies does not."""
    corrected = {**mission, "dispersions": {"parameters": {"thrust_scale": {"distribution": "fixed", "low": 1.1}, "ca_scale": {"low": 0.5, "high": 1.5}}}}
    header, _ = fly(client, {**corrected, "flights": 20})
    assert header["summary"]["apogee"] == run_mission(MissionSpec.model_validate({**corrected, "flights": 1})).nominal.summary["apogee"]
    assert header["summary"]["apogee"] > 1.1 * fly(client, mission)[0]["summary"]["apogee"]
    assert header["parameters"] == {"thrust_scale": 1.1}
    # Nor does the spread around a value count, but the value does.
    around = {**mission, "dispersions": {"parameters": {"thrust_scale": {"low": 1.05, "high": 1.15, "nominal": 1.1}}}}
    assert fly(client, {**around, "flights": 20})[0]["summary"] == header["summary"]


def test_long_flights_are_thinned_but_keep_their_events(client, mission, monkeypatch):
    monkeypatch.setattr(preview, "SAMPLES", 10)
    header, arrays = fly(client, mission)
    assert len(arrays["time"]) < 30 and arrays["time"][0] == 0.0 and arrays["time"][-1] == pytest.approx(0.4)
    assert {e["time"] for e in header["events"]} <= set(arrays["time"])


def test_no_setting_can_fill_the_memory_of_the_server(client, mission, monkeypatch):
    monkeypatch.setattr(preview, "RECORDED", 200)
    arrays = fly(client, changed(mission, "simulation.output_rate", 1e4))[1]
    assert 200 <= len(arrays["time"]) < 230, "of 4000 in a run"


def test_only_what_depends_on_a_change_is_made_again(client, mission, parts):
    mission["simulation"]["t_max"] = 0.3
    first = fly(client, mission)[0]["summary"]
    assert parts == ["vehicle", "plant"]
    for path, value, new in (
        ("controller.kp", 2.0, []), ("estimator.type", "truth", []), ("simulation.rtol", 1e-5, []), ("seed", 6, []),
        ("environment.wind.speed", 6.0, ["plant"]), ("launch.elevation_deg", 80.0, ["plant"]), ("simulation.physics", {"jet_damping": False}, ["plant"]),
        ("vehicle.stages.0.body.1.length", 0.7, ["vehicle", "plant"]),
    ):
        parts.clear()
        assert fly(client, changed(mission, path, value))[0]["summary"] != first or path in ("simulation.rtol", "seed")
        assert parts == new, path
    parts.clear()
    assert fly(client, mission)[0]["summary"] == first and parts == []


def test_a_flight_that_is_known_is_not_computed_again(client, app, mission, monkeypatch):
    first = fly(client, mission)
    monkeypatch.setattr(preview, "simulator", None)
    again = fly(client, {**mission, "name": "another name", "flights": 200})
    assert again[0] == first[0]


def test_a_new_version_of_a_file_makes_another_flight(client, workspace, mission, parts):
    motors = workspace.folder("motors")
    motors.mkdir(parents=True)
    (motors / "f1.eng").write_text(ENG.format(thrust=20.0))
    mission["vehicle"]["stages"][0]["motors"][0]["motor"] = "Test F1"
    slow = fly(client, mission)[0]["summary"]["max_speed"]
    (motors / "f1.eng").write_text(ENG.format(thrust=35.0))
    parts.clear()
    assert fly(client, mission)[0]["summary"]["max_speed"] > 1.2 * slow and parts == ["vehicle", "plant"]


def test_the_key_of_a_vehicle_follows_its_files_and_nothing_else(vehicle, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key = lambda: simulators.vehicle_key(VehicleSpec.model_validate(vehicle))  # noqa: E731
    first = key()
    (tmp_path / "notes.txt").touch()
    assert key() == first
    database = tmp_path / "aero.json"
    database.write_text("{}")
    vehicle["aero"] = {"database": str(database)}
    second = key()
    database.write_text("{ }")
    assert len({first, second, key()}) == 3


def test_mistakes_are_named(client, mission):
    def refused(body):
        r = client.post("/api/preview", json=body)
        assert r.status_code == 422, r.text
        return r.json()

    assert refused(changed(mission, "environment.wind.speed", -1.0))["errors"][0]["path"] == "environment.wind.speed"
    assert refused({**mission, "vehicle": "nope"})["errors"][0]["path"] == "vehicle"
    assert "no motor named 'X1000'" in refused(changed(mission, "vehicle.stages.0.motors.0.motor", "X1000"))["detail"]
    for controller, field in (("policy", "checkpoint"), ("firmware", "policy")):
        assert refused({**mission, "controller": {"type": controller, field: "20260101-000000-gone-0000"}})["errors"][0]["path"] == f"controller.{field}"
    fly(client, mission)  # and the next one is computed as ever


def test_whoever_looks_at_previews_finds_a_process_ready_to_fly(client, app, workspace, mission):
    workspace.root.mkdir(exist_ok=True)
    assert app.state.jobs.spare.pid is None
    fly(client, mission)
    assert until(lambda: app.state.jobs.spare.pid)


def test_that_process_knows_motors_that_have_just_appeared(client, app, workspace, mission, monkeypatch):
    """It would be of no use for the flight otherwise."""
    paths = []
    monkeypatch.setattr(app.state.jobs, "expect", lambda: paths.append(os.environ["EMBER_MOTOR_PATH"]))
    workspace.folder("motors").mkdir(parents=True)
    fly(client, mission)
    assert paths == [str(workspace.folder("motors"))]


# --- timing, with a flight that lasts as long as it is allowed to -----------------------------------------


class Endless:
    """Stands in for the simulator. Flights with a wind of 1 m/s go on until they are stopped, others are over at once."""

    def __init__(self):
        self.flying, self.most, self.stopped = 0, 0, 0
        self.winds = []

    @contextlib.contextmanager
    def __call__(self, mission):
        from ember_sim.sim.mission import build_simulator

        real = build_simulator(mission, native=False)
        fly, wind = real.fly, mission.environment.wind.speed

        def endless(ep, *, seed, should_stop):
            from ember_sim.sim.flight import FlightStopped

            self.winds.append(wind)
            self.flying += 1
            self.most = max(self.most, self.flying)
            try:
                while wind == 1.0:
                    if should_stop():
                        self.stopped += 1
                        raise FlightStopped
                    time.sleep(0.01)
                return fly(ep, seed=seed)
            finally:
                self.flying -= 1

        real.fly = endless
        yield real


@pytest.fixture
def endless(monkeypatch):
    stand_in = Endless()
    monkeypatch.setattr(preview, "simulator", stand_in)
    return stand_in


@pytest.fixture
def port(app):
    with serving(app) as port:
        yield port


def ask_and_leave(port, body):
    """Send a request like a browser and return the connection, whose closing takes it back."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request("POST", "/api/preview", json.dumps(body), {"content-type": "application/json"})
    return connection


def test_requests_that_nobody_waits_for_are_dropped(port, mission, endless):
    url = f"http://127.0.0.1:{port}/api"
    flying = ask_and_leave(port, changed(mission, "environment.wind.speed", 1.0))
    until(lambda: endless.flying)
    waiting = [ask_and_leave(port, changed(mission, "environment.wind.speed", speed)) for speed in (2.0, 3.0)]
    assert httpx.get(url + "/runs", timeout=5).json() == [], "everything else is answered meanwhile"
    for connection in (*waiting, flying):
        connection.close()
    until(lambda: endless.stopped == 1)
    last = httpx.post(url + "/preview", json=changed(mission, "environment.wind.speed", 4.0), timeout=30)
    assert last.status_code == 200 and endless.winds == [1.0, 4.0], "those that were waiting never took off"


def test_one_preview_at_a_time(port, mission, endless):
    url = f"http://127.0.0.1:{port}/api/preview"
    ask = lambda speed: httpx.post(url, json=changed(mission, "environment.wind.speed", speed), timeout=60)  # noqa: E731
    answers = []
    threads = [threading.Thread(target=lambda speed=speed: answers.append(ask(speed).status_code)) for speed in (2.0, 3.0, 4.0)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == [200] * 3 and endless.most == 1


def test_a_flight_that_takes_too_long_is_given_up(client, mission, endless, monkeypatch):
    monkeypatch.setattr(preview, "PATIENCE", 1e-3)
    r = client.post("/api/preview", json=changed(mission, "environment.wind.speed", 1.0))
    assert r.status_code == 503 and "too long for a preview" in r.json()["detail"]


def test_the_server_stops_with_a_preview_under_way(app, mission, endless):
    with serving(app, timeout_graceful_shutdown=1) as port:
        flying, waiting = [ask_and_leave(port, changed(mission, "environment.wind.speed", 1.0)) for _ in range(2)]
        until(lambda: endless.flying)
    assert endless.flying == 0
    flying.close()
    waiting.close()


def test_nobody_uses_the_physics_before_it_is_loaded(app, client):
    loaded = threading.Event()
    app.state.previews._loading = threading.Thread(target=loaded.wait, daemon=True)
    app.state.previews._loading.start()
    with ThreadPoolExecutor(1) as other:
        waiting = other.submit(client.get, "/api/motors")
        assert client.get("/api/schemas").status_code == 200, "what needs no physics is answered at once"
        assert not waiting.done()
        loaded.set()
        assert waiting.result(20).status_code == 200


def test_a_server_that_is_ended_while_it_loads_does_without_the_rehearsal(tmp_path, monkeypatch):
    loading, rehearsals = threading.Event(), []
    server = preview.Previews(RunStore(tmp_path))

    class Physics(types.ModuleType):
        @property
        def prepare(self):  # as if this were what takes so long
            loading.set()
            until(server._closed.is_set)
            return lambda: rehearsals.append("flown")

    monkeypatch.setitem(sys.modules, "ember_sim.sim.mission", Physics("mission"))
    server.get_ready()
    until(loading.is_set)
    server.close()
    server._loading.join(20)
    assert rehearsals == []
