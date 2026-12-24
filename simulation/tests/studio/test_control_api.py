import math
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from ember_sim.studio import container
from ember_sim.studio.memo import Memo

EXAMPLES = Path(__file__).parents[2] / "configs"
#: Names of what is one number for each instant of the burn.
SWEEP = {"time", "steers", "stable", "gain_margin_db", "gain_reduction_db", "phase_margin_deg", "crossover", "delay_margin", "disc_margin", "growth_rate", "least_gain", "most_gain"}


@pytest.fixture
def atlas(workspace):
    """The id of a rocket that is steered by its nozzle."""
    folder = workspace.root / "configs" / "vehicles"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLES / "vehicles" / "atlas.yaml", folder)
    return "atlas"


def analyze(client, vehicle, controller, **more):
    return client.post("/api/control/analyze", json={"vehicle": vehicle, "controller": controller, **more})


# --- stability ------------------------------------------------------------------------------------------


def test_stability_of_a_loop(client, atlas):
    """The numbers are those of the analysis the command line uses, at every instant and at the one looked at closely."""
    from ember_sim.control.analysis import loop_analysis
    from ember_sim.control.pid import PidController
    from ember_sim.io.v1_yaml import load_vehicle
    from ember_sim.sim.vehicle import compile_vehicle
    from ember_sim.spec import EnvironmentSpec, EstimatorSpec, PidSpec

    controller = {"type": "pid", "kp": 0.6, "ki": 0.1, "kd": 0.12}
    answer = analyze(client, atlas, controller, time=2.0).json()
    vehicle = compile_vehicle(load_vehicle(EXAMPLES / "vehicles" / "atlas.yaml"), EnvironmentSpec())
    expected = loop_analysis(vehicle, PidController.from_spec(PidSpec(**{k: v for k, v in controller.items() if k != "type"}), vehicle, dt=0.01), EstimatorSpec(type="mahony"), answer["time"], sweep=2)

    assert abs(answer["time"] - 2.0) < 0.06 and answer["stable"] is True
    i = answer["sweep"]["time"].index(answer["time"])
    for name in ("gain_margin_db", "gain_reduction_db", "phase_margin_deg", "crossover", "delay_margin", "disc_margin"):
        assert answer["sweep"][name][i] == pytest.approx(float(expected[name]), rel=1e-3), name
    np.testing.assert_allclose(answer["closed_loop_poles"], expected["closed_loop_poles"], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(answer["gain_db"], expected["gain_db"], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(answer["step_tilt"], expected["step_tilt"], rtol=1e-3, atol=1e-3)
    parts = answer["phase"]
    assert sum(parts[name] for name in ("controller", "servo", "delay", "sampling", "airframe")) == pytest.approx(parts["margin"], abs=0.01)
    assert parts["margin"] == pytest.approx(answer["sweep"]["phase_margin_deg"][i], abs=0.1)


def test_a_policy_on_the_flight_computer_is_as_stable_as_the_policy(client, app, atlas):
    """Its C++ code keeps its memory as bytes, which cannot be differentiated."""
    from deploy.policies import steady_hand

    from ember_sim.learn.policy import save_policy

    run = app.state.runs.create("train", "steady hand", {})
    save_policy(run.file("checkpoints", "best.pt"), steady_hand())
    board = analyze(client, atlas, {"type": "firmware", "policy": run.id}).json()
    assert board == analyze(client, atlas, {"type": "policy", "checkpoint": run.id}).json() != analyze(client, atlas, {"type": "firmware"}).json()
    refused = analyze(client, atlas, {"type": "firmware", "policy": "nobody"})
    assert refused.status_code == 422 and "neither a checkpoint file nor a run" in refused.json()["detail"]


def test_everything_over_the_burn(client, atlas):
    answer = analyze(client, atlas, {"type": "pid"}).json()
    sweep, burn = answer["sweep"], answer["burn"]
    assert set(sweep) == SWEEP and set(burn) == {"time", "thrust", "speed", "altitude", "authority", "tipping"}
    assert len({len(values) for values in (*sweep.values(), *burn.values())}) == 1
    assert sweep["time"] == sorted(sweep["time"]) == burn["time"]
    # Without another wish it is about the worst instant, and that stays known when somebody looks elsewhere.
    assert answer["time"] == answer["worst"]
    other = analyze(client, atlas, {"type": "pid"}, time=sweep["time"][-1]).json()
    assert other["time"] == sweep["time"][-1] and other["worst"] == answer["worst"] and other["sweep"] == sweep
    # A margin of an unstable loop is unknown, which JSON says with null, and the gains that would do are given instead.
    for stable, margin, low, high in zip(sweep["stable"], sweep["gain_margin_db"], sweep["least_gain"], sweep["most_gain"]):
        assert (margin is None) == (not stable) and (low < 1.0 < high) == stable
    assert answer["growth"] >= 1.0


def test_wind_moves_the_loop(client, atlas):
    calm, windy = (analyze(client, atlas, {"type": "pid", "kp": 0.6}, environment={"wind": {"model": "constant", "speed": speed}}).json() for speed in (0.0, 12.0))
    assert calm["burn"]["tipping"][-1] != pytest.approx(windy["burn"]["tipping"][-1], rel=1e-3)


def test_gains_over_the_burn(client, atlas):
    def gains(controller):
        r = client.post("/api/control/gains", json={"vehicle": atlas, "controller": controller})
        assert r.status_code == 200, r.text
        return r.json()

    fixed = gains({"type": "pid", "kp": 0.6})
    assert fixed["gains"]["kp"] == [0.6, 0.6] and len(fixed["time"]) == 2
    scheduled = gains({"type": "pid", "schedule": "authority"})
    burn = analyze(client, atlas, {"type": "pid"}).json()["burn"]
    authority = np.interp(scheduled["time"], burn["time"], burn["authority"])
    # The gain goes down where the nozzle has more to say, so that a tilt gets the same answer all along.
    answers = np.array(scheduled["gains"]["kp"]) * authority
    assert np.ptp(authority) > 0.8 * authority.mean() and np.ptp(answers) < 0.3 * answers.mean()
    assert {len(v) for v in gains({"type": "lqr"})["gains"].values()} == {len(gains({"type": "lqr"})["time"])}
    assert gains({"type": "indi"}) == {"time": [], "gains": {}}


def test_mistakes(client, atlas, vehicle):
    def refused(r, path, word):
        assert r.status_code == 422, r.text
        body = r.json()
        assert [e["path"] for e in body["errors"]] == ([path] if path else []) and word in body["detail"], body

    refused(analyze(client, atlas, {"type": "pid", "kp": -1.0}), "controller.kp", "greater")
    refused(analyze(client, atlas, {"type": "none"}), "controller", "nothing moves the nozzle")
    refused(analyze(client, atlas, {"type": "policy", "checkpoint": "nobody-trained-it"}), "controller.checkpoint", "nobody-trained-it")
    refused(analyze(client, "nowhere", {"type": "pid"}), "vehicle", "nowhere")
    refused(analyze(client, vehicle, {"type": "pid"}), "", "gimbal")      # it stands on fins
    refused(client.post("/api/control/try", json={"vehicle": atlas, "flights": 2}), "flights", "one flight")


# --- quick flights ----------------------------------------------------------------------------------------


@pytest.mark.slow
def test_a_flight_without_a_run(client, workspace, atlas, monkeypatch):
    monkeypatch.delenv("XDG_CACHE_HOME")        # where the compiled rocket of other tests may already be
    mission = {
        "vehicle": atlas, "launch": {"mode": "pad", "elevation_deg": 87.0, "azimuth_deg": 90.0}, "estimator": {"type": "mahony"},
        "simulation": {"stop": "burnout", "rtol": 1e-4, "output_rate": 50},
    }
    flown = {}
    for name in ("pid", "lqr"):
        r = client.post("/api/control/try", json={**mission, "controller": {"type": name}})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == container.MEDIA_TYPE
        flown[name] = container.decode(r.content)
    for header, channels in flown.values():
        assert [e["name"] for e in header["events"]][:2] == ["ignition", "liftoff"]
        tilt = np.degrees(channels["tilt"])
        assert tilt[0] == pytest.approx(3.0, abs=0.01) and tilt[-1] < 3.0 and math.isfinite(tilt.sum())
    assert not np.allclose(flown["pid"][1]["tilt"], flown["lqr"][1]["tilt"], atol=1e-3)
    weak = client.post("/api/control/try", json={**mission, "controller": {"type": "pid"}, "dispersions": {"parameters": {"thrust_scale": {"distribution": "fixed", "low": 0.9}}}})
    assert container.decode(weak.content)[0]["summary"]["max_speed"] < 0.9 * flown["pid"][0]["summary"]["max_speed"], "a rocket that was calibrated"
    assert client.get("/api/runs").json() == []


# --- saved controllers ---------------------------------------------------------------------------------------


def test_life_of_a_saved_controller(client, workspace, atlas):
    spec = {"name": "Soft PID", "vehicle": atlas, "controller": {"type": "pid", "kp": 0.5}, "estimator": {"type": "mahony"}}
    assert client.get("/api/controllers").json() == []
    r = client.post("/api/controllers", json={"spec": spec})
    assert r.status_code == 201 and r.json()["id"] == "soft-pid" and r.json()["spec"]["controller"]["kd"] == 0.15
    assert (workspace.root / "configs" / "controllers" / "soft-pid.yaml").is_file()
    row, = client.get("/api/controllers").json()
    assert (row["id"], row["name"], row["vehicle"]) == ("soft-pid", "Soft PID", "atlas")
    assert row["controller"] == r.json()["spec"]["controller"] and row["estimator"]["type"] == "mahony"
    spec["controller"]["kp"] = 0.55
    assert client.put("/api/controllers/soft-pid", json={"spec": spec}).json()["spec"]["controller"]["kp"] == 0.55
    assert client.delete("/api/controllers/soft-pid").status_code == 200
    assert client.get("/api/controllers").json() == []


def test_a_controller_belongs_to_a_file_or_to_no_vehicle_at_all(client, workspace, vehicle):
    """A design that has no file yet would be copied into the file of the controller, and nobody would find it there."""
    r = client.post("/api/controllers", json={"spec": {"name": "x", "vehicle": vehicle, "controller": {"type": "lqr"}}})
    assert r.status_code == 201 and r.json()["spec"]["vehicle"] is None
    workspace.save("controllers", "broken", b"name: broken\ncontroller: {type: pid, kp: a lot}\n")
    broken, good = sorted(client.get("/api/controllers").json(), key=lambda row: "error" not in row)
    assert broken["controller"] is None and "kp" in broken["error"] and good["controller"]["type"] == "lqr"


# --- what is kept ---------------------------------------------------------------------------------------------


def test_requests_at_the_same_time_share_the_work():
    memo, made, start = Memo(2), [], threading.Barrier(4)

    def make():
        made.append(1)
        threading.Event().wait(0.05)
        return object()

    results = []
    threads = [threading.Thread(target=lambda: (start.wait(), results.append(memo.get("a", make)))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1 and len(results) == 4 and len({id(r) for r in results}) == 1


def test_the_oldest_result_goes_and_a_failure_is_tried_again():
    memo, made = Memo(2), []

    def make(key):
        def run():
            made.append(key)
            return key
        return run

    for key in "abacab":        # a is used again before c needs a place, so b goes
        assert memo.get(key, make(key)) == key
    assert made == ["a", "b", "c", "b"]

    def fail():
        raise OSError("the disk is full")

    with pytest.raises(OSError):
        memo.get("d", fail)
    assert memo.get("d", make("d")) == "d"
