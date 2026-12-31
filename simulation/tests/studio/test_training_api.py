import shutil
from pathlib import Path

import numpy as np
import pytest
from deploy.policies import atlas_spec, steady_hand
from studio_support import until

from ember_sim.learn.policy import save_policy
from ember_sim.runs import FINAL
from ember_sim.spec import PolicyNetSpec, TrainingSpec
from ember_sim.studio import container

EXAMPLES = Path(__file__).parents[2] / "configs"


@pytest.fixture
def training():
    """What the browser sends: the vehicle inline, whatever has a default left out."""
    return {"name": "Steady hand", "vehicle": atlas_spec().model_dump(mode="json", by_alias=True)}


@pytest.fixture
def check(client, training):
    return lambda **settings: client.post("/api/trainings/check", json={"spec": {**training, **settings}})


def test_the_examples_are_listed_and_saved(client, workspace):
    shutil.copytree(EXAMPLES, workspace.root / "configs")
    rows = {r["id"]: r for r in client.get("/api/trainings").json()}
    assert len(rows) >= 8 and all("error" not in r and r["description"] and r["vehicle"] in ("atlas", "atlas-polar") for r in rows.values())
    assert rows["atlas_shac"]["algorithm"] == "shac" and rows["atlas_landing"]["task"] == "landing"
    spec = client.get("/api/trainings/atlas_shac").json()["spec"]
    spec["num_envs"] = 64
    assert client.put("/api/trainings/atlas_shac", json={"spec": spec}).json()["spec"]["num_envs"] == 64
    assert client.get("/api/trainings").json()[[*rows].index("atlas_shac")]["description"] == rows["atlas_shac"]["description"]
    assert client.post("/api/trainings", json={"spec": {**spec, "name": "Fewer rockets"}}).json()["id"] == "fewer-rockets"
    assert client.delete("/api/trainings/fewer-rockets").status_code == 200


def test_a_training_is_checked_before_it_starts(check):
    answer = check(policy={"hidden": [32, 32], "observations": ["attitude_error", "body_rate"], "history": 2}).json()
    assert answer["sizes"] == [10, 32, 32, 2] and answer["weights"] == 11 * 32 + 33 * 32 + 33 * 2
    assert answer["inputs"][0] == "attitude_error.x" and answer["inputs"][-1] == "body_rate.z@-1"
    assert answer["obstacle"] is None and answer["episode"]["seconds"] == pytest.approx(answer["period"] * answer["episode"]["steps"]) and answer["episode"]["seconds"] > 3
    assert 0 < answer["cost"]["load"] < 0.01 and answer["cost"]["flash"] > 4 * answer["weights"]
    seeing = check(policy={"observations": ["attitude_error", "velocity"]}).json()
    assert "sees velocity" in seeing["obstacle"]


def test_settings_that_do_not_go_together_name_their_field(check, client, app, training):
    def complaint(**settings):
        r = check(**settings)
        assert r.status_code == 422, r.text
        return r.json()["errors"][0]

    assert complaint(num_envs=0)["path"] == "num_envs"
    assert complaint(task={"type": "ascent", "initial_tilt_deg": 50})["path"] == "task.initial_tilt_deg"
    assert complaint(algorithm={"type": "es", "population": 16}, num_envs=100, policy={"type": "linear"})["path"] == "num_envs"
    assert complaint(algorithm={"type": "sac"}, policy={"type": "gru"})["path"] == "policy.type"
    assert "neither a checkpoint file nor a run" in client.post("/api/trainings/check", json={"spec": {**training, "init_from": "nobody"}}).json()["detail"]
    run = trained(app, training)
    assert complaint(init_from=run.id)["path"] == "policy.type"
    assert check(init_from=run.id, policy=run.config["policy"]).status_code == 200


def trained(app, training, kind="train"):
    policy = steady_hand(0.8, 0.15)
    spec = TrainingSpec.model_validate({**training, "policy": policy.interface.spec.model_dump(mode="json")})
    run = app.state.runs.create(kind, spec.name, spec)
    for name in ("best.pt", "last.pt"):
        save_policy(run.file("checkpoints", name), policy, iteration=30, env_steps=1000, minutes=0.5)
    return run


def test_what_a_policy_does(client, app, training):
    run = trained(app, training)
    header, arrays = container.decode(client.get(f"/api/runs/{run.id}/policy").content)
    assert header["checkpoint"] == "best.pt" and header["iteration"] == 30 and header["sizes"] == [5, 2] and header["weights"] == 12
    np.testing.assert_allclose(header["gains"][0][0], [0.8, 0.15], rtol=0.1)
    np.testing.assert_allclose(header["centre"], 0.0, atol=1e-9)
    np.testing.assert_allclose(header["pid_gains"], [0.8, 0.15], rtol=0.03)      # the integral adds a little
    moments, points = len(arrays["time"]), len(arrays["tilt"])
    assert arrays["command"].shape == (moments, 2, points, points) and arrays["pid"].shape == (points, points)
    assert client.get(f"/api/runs/{run.id}/policy?checkpoint=last.pt").status_code == 200
    assert client.get(f"/api/runs/{run.id}/policy?checkpoint=../run.json").status_code == 404
    assert client.get(f"/api/runs/{trained(app, training, 'flight').id}/policy").status_code == 409


def test_experience_with_every_algorithm(client, app, training):
    runs = [trained(app, training), trained(app, {**training, "algorithm": {"type": "ppo"}}), trained(app, training)]
    app.state.runs.create("train", "of another version", {"algorithm": "shac"})
    known = {name: [r["id"] for r in rows] for name, rows in client.get("/api/algorithms").json().items()}
    assert set(known) == {"bptt", "ppo"} and known["ppo"] == [runs[1].id] and set(known["bptt"]) == {runs[0].id, runs[2].id}
    assert client.get("/api/algorithms").json()["ppo"] == [{"id": runs[1].id, "vehicle": "Atlas", "task": "ascent"}]


def test_a_stopped_training_goes_on(client, app, training):
    run = app.state.runs.create("train", "wait", TrainingSpec.model_validate({**training, "policy": PolicyNetSpec()}))
    assert client.post(f"/api/runs/{run.id}/resume").status_code == 409      # nothing to go on from
    run.file("checkpoints", "last.pt").touch()
    run.start()
    assert client.post(f"/api/runs/{run.id}/resume").status_code == 409      # still at work
    run.request_stop()
    run.finish()
    assert run.info["status"] == "stopped"
    assert client.post(f"/api/runs/{run.id}/resume").json()["status"] in ("queued", "running")
    until(lambda: run.info["status"] == "running" and run.info["progress"] == 0.5)
    client.post(f"/api/runs/{run.id}/stop")
    info = until(lambda: run.info["status"] in FINAL and run.info)
    assert info["status"] == "stopped" and info["summary"] == {"finished": "cleanly"}
