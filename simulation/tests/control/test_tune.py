"""Tuning gains: the space that is searched, the flights a candidate is judged by, and whether better gains come out."""

import json
import math

import numpy as np
import pytest
import torch
import yaml
from control.hopper import CROOKED, GENTLE, eager, hopper  # noqa: F401
from pydantic import TypeAdapter

from ember_sim import jobs
from ember_sim.control import tune as tuning
from ember_sim.control.evaluate import Comparison
from ember_sim.control.tune import Descent, Range, Space, Trials, objective, tune
from ember_sim.core.math3d import body_axis_w
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.runs import RunStore
from ember_sim.sim.loop import ActuatorChain
from ember_sim.spec import (
    ControllerSpec, DispersionSpec, EstimatorSpec, FirmwareSpec, Gimbal, IndiSpec, LaunchSpec, LqrSpec, MppiSpec, NoController, PidSpec, PolicySpec, TuneSpec,
)

#: Hunts wildly on the small rocket
HOT = PidSpec(kp=1.2, ki=0.0, kd=0.15)
ROD = LaunchSpec(mode="rail", rail_length=0.4, elevation_deg=80, azimuth_deg=90)


def specification(controller=GENTLE, **kw) -> TuneSpec:
    return TuneSpec(**{"vehicle": hopper(), "controller": controller, "dispersions": CROOKED, "estimator": EstimatorSpec(type="noisy"), "flights": 4, "iterations": 3, **kw})


# --- space ---------------------------------------------------------------------------------------------


def test_ranges_go_by_ratio_or_evenly():
    gain, offset = Range(0.1, 10.0), Range(-1.0, 3.0)
    assert gain.place(1.0) == pytest.approx(0.5) and gain.value(0.75) == pytest.approx(10**0.5)
    assert offset.place(0.0) == 0.25 and offset.value(0.5) == 1.0
    assert gain.place(1e-9) == 0.0 and gain.place(1e9) == 1.0


def test_the_main_gains_are_searched_around_where_they_are():
    space = Space(PidSpec(kp=0.8, ki=0.0, kd=0.15), {})
    assert space.names == ["kp", "kd"], "an integral that is switched off stays off"
    np.testing.assert_allclose(space.start, 0.5)
    assert space.specification(space.start) == PidSpec(kp=0.8, ki=0.0, kd=0.15)
    assert space.values([0.0, 1.0]) == pytest.approx({"kp": 0.1, "kd": 1.2})
    assert Space(LqrSpec(), {}).names == ["rate_max_deg_s", "integral_max_deg_s", "gimbal_max_deg"] and Space(IndiSpec(), {}).names[2] == "filter_hz"


def test_space_folds_back_at_its_walls():
    space = Space(PidSpec(), {"kp": (0.2, 2.0), "integral_limit_deg": (0.0, 4.0)})
    assert space.values([-0.3, 1.2]) == pytest.approx(space.values([0.3, 0.8])) and space.values([2.1, 0.5]) == pytest.approx(space.values([0.1, 0.5]))
    assert space.specification([0.0, 0.25]) == PidSpec(kp=0.2, integral_limit_deg=1.0)


def test_a_start_outside_the_bounds_begins_at_the_nearest_gain():
    space = Space(PidSpec(kp=0.8), {"kp": (1.0, 4.0)})
    assert space.start.tolist() == [0.0] and not space.holds_controller and Space(PidSpec(), {}).holds_controller


def test_whole_numbers_stay_whole():
    assert Space(LqrSpec(), {"knots": (10, 80)}).specification([0.51]).knots == round(10 * 8**0.51)


@pytest.mark.parametrize("controller, bounds, message", [
    (NoController(), {}, "type 'none' has no gains to tune; choose one of pid"),
    (PolicySpec(checkpoint="x.pt"), {}, "train the policy further"),
    (FirmwareSpec(policy="x.pt"), {}, "the policy on board steers"),
    (MppiSpec(), {}, "type 'mppi' has no gains"),
    (PidSpec(kp=0, ki=0, kd=0), {}, "kp, ki, kd are all zero"),
    (PidSpec(), {"kq": (0, 1)}, "'kq' is not a number of a 'pid' controller; it has kp, ki, kd, integral_limit_deg"),
    (PidSpec(), {"schedule": (0, 1)}, "'schedule' is not a number"),
    (PidSpec(), {"kp": (2.0, 1.0)}, "the range of 'kp' is empty"),
    (PidSpec(), {"kp": (-1.0, 1.0)}, "greater than or equal to 0"),
])
def test_mistakes_are_named(controller, bounds, message):
    with pytest.raises(ValueError, match=message):
        Space(controller, bounds)


def test_objective_blends_the_average_with_the_worst_tenth():
    cost = torch.stack([torch.arange(20.0), torch.full((20,), 10.0)])
    torch.testing.assert_close(objective(cost, 0.0), torch.tensor([9.5, 10.0]))
    torch.testing.assert_close(objective(cost, 1.0), torch.tensor([18.5, 10.0]))
    torch.testing.assert_close(objective(cost, 0.25), torch.tensor([0.75 * 9.5 + 0.25 * 18.5, 10.0]))
    assert objective(torch.tensor([1.0, 2.0, 4.0]), 1.0) == 4.0


# --- flights -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loose():
    """The small rocket with half a degree of free play in the linkage."""
    spec = hopper()
    spec.stages[0].motors[0].gimbal.backlash_deg = 0.5
    return spec


def test_candidates_fly_the_same_flights(loose):
    trials = Trials(specification(vehicle=loose, estimator=EstimatorSpec(type="truth")), 4, rounds=1)
    flown = trials.fly([trials.build(GENTLE), trials.build(HOT), None, trials.build(GENTLE)])
    assert flown.cost.shape == (4, 4) and torch.equal(flown.cost[0], flown.cost[3]) and not torch.equal(flown.cost[0], flown.cost[1])
    assert len(set(flown.cost[0].tolist())) == 4 and torch.isinf(flown.cost[2]).all() and flown.held[0].all()


def test_candidates_start_from_the_rod(loose):
    """It holds them for as long as the tail has not moved by its length."""
    env = Trials(specification(vehicle=loose, launch=ROD, dispersions=DispersionSpec()), 1, rounds=1).env
    env.reset()
    travelled = lambda: env.plant.guide.travel(env.state.x[:, S.POS], env.state.cg, env.state.ctx.ep)  # noqa: E731
    nose = body_axis_w(env.state.x[:, S.QUAT]).mean(dim=0)
    assert math.degrees(math.atan2(nose[0], nose[2])) == pytest.approx(10.0, abs=1.5), "it leans to the east, but for the tilt of each flight"
    while (env.state.ctx.on_rail > 0.5).any():
        assert travelled()[env.state.ctx.on_rail > 0.5].max() <= 0.4
        env.step(torch.zeros(4, 2))
    assert 0.4 < travelled().min() < 0.6
    with pytest.raises(ValueError, match="choose the launch mode 'pad' or 'rail'"):
        Trials(specification(launch=LaunchSpec(mode="free")), 1, rounds=1)


def test_exact_derivative_of_free_play():
    """Within the play nothing moves, whatever the command does. Beyond it the linkage follows. The gradient made for
    learning from scratch says that it always follows."""
    play = Gimbal(pivot=0, limit_deg=45, backlash_deg=math.degrees(0.2))
    for exact, expected in ((True, [0.0, 1.0, 1.0]), (False, [1.0, 1.0, 1.0])):
        chain, command = ActuatorChain(play), torch.tensor([[0.05, 0], [0.3, 0], [-0.3, 0]], dtype=torch.float64, requires_grad=True)
        chain.exact_play = exact
        moved, _ = chain(command, EpisodeParams.nominal(3, dtype=torch.float64), chain.initial_memory(3, dtype=torch.float64))
        torch.testing.assert_close(moved[:, 0], torch.tensor([0.0, 0.2, -0.2], dtype=torch.float64))
        assert torch.autograd.grad(moved[:, 0].sum(), command)[0][:, 0].tolist() == expected


def test_gradient_of_a_flight_matches_differences(loose):
    """Slope of the cost of each flight by kp and kd: through sensors, controller, linkage and physics, and from
    neighbouring gains."""
    spec, h = specification(PidSpec(kp=0.6, ki=0.0, kd=0.08), vehicle=loose, method="gradient", estimator=EstimatorSpec(type="truth")), 1e-3
    space, trials = Space(spec.controller, {}), Trials(spec, 5, rounds=1)
    pid = Descent(spec, space, trials).pid
    around = torch.as_tensor(space.start) + h * torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float64)
    around = around.repeat_interleave(4, dim=0).requires_grad_(True)
    gains = {name: r.value(around[:, k : k + 1]) for k, (name, r) in enumerate(space.ranges.items())}
    memory = [pid.initial_memory(20, dtype=torch.float64)]

    def steer(nav, ref):
        command, memory[0] = torch.func.functional_call(pid, gains, (nav, ref, memory[0]))
        return command

    cost = trials.steer(steer).cost
    cost.sum().backward()
    c = cost.detach()
    differences = torch.stack([c[1] - c[2], c[3] - c[4]], dim=-1) / (2 * h)
    assert (around.grad[:4] - differences).norm() < 0.03 * differences.norm()


# --- searches -------------------------------------------------------------------------------------------------


@pytest.fixture
def small(monkeypatch):
    for name, value in (("_CANDIDATES", 6), ("_RUN_OFF", 1), ("_CHECKED", 4), ("_INSTANTS", 5)):
        monkeypatch.setattr(tuning, name, value)
    monkeypatch.setattr(tuning.Evolution, "candidates", 6)


@pytest.mark.slow
@pytest.mark.parametrize("method, share", [("cma", 0.6), ("gradient", 0.75)])
def test_better_gains_come_out(small, loose, method, share):
    """Starting from gains with which the rocket hunts."""
    rows = []
    found = tune(specification(HOT, vehicle=loose, method=method, iterations=6), report=lambda i, metrics: rows.append((i, metrics)))
    assert [i for i, _ in rows] == list(range(6)) and {"objective", "success_rate", "kp", "kd"} <= rows[0][1].keys()
    assert found.objective["after"] < share * found.objective["before"] and found.controller.kp < HOT.kp
    assert found.gains()["kp"] == {"before": 1.2, "after": found.controller.kp, "low": 1.2 / 8, "high": 1.2 * 8}
    assert found.margins["before"].keys() == found.margins["after"].keys() and 0.0 <= found.margins["after"]["stable_share"] <= 1.0


@pytest.mark.slow
def test_the_job_leaves_controller_and_comparison(small, eager, tmp_path, monkeypatch):  # noqa: F811
    compared = []
    monkeypatch.setattr(tuning, "Comparison", lambda spec: compared.append(spec) or Comparison(spec))
    run = jobs.create_job(RunStore(tmp_path), "tune", specification(HOT, iterations=2, launch=ROD))
    summary = jobs.execute(run)
    assert [spec.launch for spec in compared] == [ROD], "the last flights start as those of the search did"
    assert run.info["status"] == "done" and len(run.metrics()) == 2 and run.metrics()[1]["iteration"] == 1
    best = TypeAdapter(ControllerSpec).validate_python(yaml.safe_load((run.path / "artifacts" / "controller.yaml").read_text()))
    assert best.model_dump(mode="json") == summary["controller"] and summary["gains"]["kp"]["after"] == best.kp
    report = json.loads((run.path / "artifacts" / "comparison.json").read_text())
    assert [c["name"] for c in report["contenders"]] == ["before", "after"] and report["contenders"][1]["controller"]["kp"] == best.kp
    assert summary["contenders"].keys() == summary["margins"].keys() == summary["objective"].keys() == {"before", "after"} and run.snapshots() == [0, 1]


@pytest.mark.slow
def test_a_stopped_job_keeps_what_it_has_found(small, eager, tmp_path, monkeypatch):  # noqa: F811
    run = jobs.create_job(RunStore(tmp_path), "tune", specification(HOT, iterations=5))
    monkeypatch.setattr(type(run), "should_stop", lambda self: (self.path / "metrics.jsonl").exists())
    summary = jobs.execute(run)
    assert run.info["status"] == "stopped" and len(run.metrics()) == 1
    assert summary["controller"]["kp"] != HOT.kp and summary["contenders"] == {} and (run.path / "artifacts" / "controller.yaml").exists()


def test_the_starting_point_competes_but_only_within_the_bounds(small, monkeypatch):
    """The costs of the finalists are made up: the starting point is the cheapest, and among the others the lowest kp.
    With the starting point out of bounds that is the edge, where the search began."""
    for bounds, expected, cost_after in (({}, 0.4, 1.0), ({"kp": (0.5, 1.0)}, 0.5, 1.5)):
        spec = specification(GENTLE, bounds=bounds)
        space, seen = Space(spec.controller, spec.bounds), []

        class Judge:
            candidates = 6

            def build(self, controller):
                return controller

            def try_to_build(self, controller):
                return None if controller.kp > 0.9 else controller

            def fly(self, controllers):
                seen.append(controllers)    # noqa: B023
                cost = [math.inf if c is None else 1.0 if c == GENTLE else 1.0 + c.kp for c in controllers]
                return tuning.Flown(torch.tensor(cost)[:, None].expand(-1, 4), None)

        names = len(space.names)
        path = [space.start, np.full(names, space.ranges["kp"].place(0.95)), np.full(names, space.ranges["kp"].place(0.6))]
        best, costs = tuning.run_off(spec, space, Judge(), path)
        assert best.kp == pytest.approx(expected, rel=1e-3) and costs == {"before": 1.0, "after": pytest.approx(cost_after, rel=1e-3)}
        assert len(seen[0]) == 6 and None in seen[0]


def test_gradients_are_for_pids_only():
    with pytest.raises(ValueError, match="needs a controller of the type 'pid', not 'indi'; use the method 'cma'"):
        tune(specification(IndiSpec(), method="gradient"))
