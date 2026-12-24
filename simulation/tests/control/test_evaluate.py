"""Comparisons of controllers: what is measured, whether the conditions are the same, and what is concluded."""

import json
import math

import numpy as np
import pytest
from control.firmware_pid import COMPILER
from control.flying import atlas_spec
from control.hopper import CROOKED, GENTLE, eager, hopper  # noqa: F401

from ember_sim import jobs
from ember_sim.control import evaluate
from ember_sim.control.evaluate import Entrant, Judged, compare, judge, measures, paired, starts
from ember_sim.runs import RunStore, Snapshot
from ember_sim.sim.mission import run_mission
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.sim.statistics import headline_numbers
from ember_sim.spec import Contender, EstimatorSpec, EvaluationSpec, FirmwareSpec, LaunchSpec, LqrSpec, MissionSpec, NoController, PidSpec, PolicySpec, SimulationSpec

MEASURES = measures("tilt")
LIMITS = dict(max_tilt=math.radians(45.0), gimbal_limit=math.radians(5.0), angle="tilt")


# --- one flight ----------------------------------------------------------------------------------


def flight(tilt_deg, *, error_deg=None, command_deg=0.0, burnout: float = 2.0, end: float = 4.0, events=("liftoff",)) -> Flight:
    """Leaves the pad at 0.2 s and is steered until ``burnout``; ``tilt_deg`` and ``command_deg`` are functions of time or numbers, and so is
    ``error_deg``, which is the tilt unless the guidance wants something else than the nose up."""
    time = np.arange(0.0, end + 1e-9, 0.01)
    of = lambda f: np.broadcast_to(f(time) if callable(f) else f, time.shape).astype(float)  # noqa: E731
    steered = time < burnout
    blank = np.where(steered, 0.0, np.nan)
    data = {
        "tilt": np.radians(of(tilt_deg)), "attitude_error": np.radians(of(tilt_deg if error_deg is None else error_deg)) + blank,
        "gimbal_command": np.radians(np.stack([of(command_deg), 0 * time], axis=1)) + blank[:, None],
        "position": np.stack([3.0 * time, 4.0 * time, 10.0 * time], axis=1), "altitude": 10.0 * time, "speed": 0 * time, "acceleration": np.zeros((len(time), 3)),
    }
    happened = [*(FlightEvent(name, 0.2, 0.0, 0.0) for name in events), FlightEvent("burnout", burnout, 0.0, 0.0)]
    return Flight(time, data, happened, headline_numbers(time, data, happened))


def test_numbers_of_a_flight_worked_by_hand():
    j = judge(flight(lambda t: np.where(t < 0.2, 9.0, 2.0 + t), command_deg=lambda t: 3.0 * np.sin(2 * np.pi * t)), **LIMITS)
    assert j.outcome == "held" and math.isnan(j.lost_at) and j.numbers.keys() == MEASURES.keys()
    t = np.arange(0.2, 2.005, 0.01)     # from leaving the pad to burnout
    assert j.numbers["tilt_rms_deg"] == pytest.approx(np.sqrt(np.mean((2 + t) ** 2)))
    assert j.numbers["tilt_max_deg"] == pytest.approx(4.0) and j.numbers["tilt_end_deg"] == pytest.approx(4.0)
    assert j.numbers["drift"] == pytest.approx(5 * 2.0) and j.numbers["apogee"] == 40.0
    assert j.numbers["gimbal_rms_deg"] == pytest.approx(3.0 / math.sqrt(2), rel=0.1)
    assert j.numbers["gimbal_speed_deg_s"] == pytest.approx(4 * 3.0, rel=0.05), "four times the amplitude in every period"
    assert len(j.history) == 100 and j.history[0] == pytest.approx(9.0) and j.history[50] == pytest.approx(3.0)


def test_loss_of_control_is_the_first_time_beyond_the_limit_while_steered():
    j = judge(flight(lambda t: 50.0 * t), **LIMITS)
    assert j.outcome == "lost" and j.lost_at == pytest.approx(0.91)
    assert judge(flight(lambda t: 170.0 * (t > 2.5)), **LIMITS).outcome == "held", "tumbling after burnout is nobody's fault"
    assert judge(flight(lambda t: 90.0 * (t < 0.1)), **LIMITS).outcome == "held", "nor is what happened on the pad"


def test_with_another_guidance_the_attitude_error_counts_and_is_not_called_tilt():
    """A rocket that leans by 50 degrees because it shall, and is 2 degrees off that."""
    leaning = judge(flight(50.0, error_deg=2.0), **{**LIMITS, "angle": "error"})
    assert leaning.outcome == "held" and leaning.numbers.keys() == measures("error").keys() and not any("tilt" in name for name in leaning.numbers)
    assert (leaning.numbers["error_rms_deg"], leaning.numbers["error_max_deg"], leaning.numbers["error_end_deg"]) == pytest.approx((2.0, 2.0, 2.0))
    assert judge(flight(0.0, error_deg=50.0), **{**LIMITS, "angle": "error"}).outcome == "lost"
    assert [m.label for m in measures("error").values()][:3] == ["RMS attitude error", "Max attitude error", "Attitude error at burnout"]


def test_commands_beyond_the_stops_count_as_full_deflection():
    j = judge(flight(0.0, command_deg=lambda t: np.where(t < 1.0, 30.0, -30.0)), **LIMITS)
    assert j.numbers["gimbal_rms_deg"] == pytest.approx(5.0) and j.numbers["gimbal_speed_deg_s"] == pytest.approx(10.0 / 1.79, rel=0.01)


def test_flights_that_never_were():
    stayed = judge(flight(0.0, events=("no_liftoff",)), **LIMITS)
    broken = judge(Flight(np.zeros(0), {}, [FlightEvent("failed", 0.0, 0.0, 0.0)], {"apogee": math.nan}), **LIMITS)
    assert (stayed.outcome, broken.outcome) == ("no_liftoff", "failed")
    assert all(math.isnan(v) for v in [*stayed.numbers.values(), *broken.numbers.values()]) and len(stayed.history) == 0


# --- two contenders ---------------------------------------------------------------------------------


def entrant(name: str, held: str, tilt) -> Entrant:
    """``held`` has a letter for every flight, x for a lost one."""
    values = np.broadcast_to(tilt, len(held))
    return Entrant(name, None, [Judged("lost" if h == "x" else "held", math.nan, dict.fromkeys(MEASURES, float(v)), np.zeros(1)) for h, v in zip(held, values)], [])


def test_pairs_are_judged_by_the_flights_that_only_one_of_them_held():
    """Eight flights that only the second held and one the other way round: by the binomial distribution such a
    split or a worse one happens by chance in 2 (1 + 9) / 2^9 of all cases."""
    p = paired(entrant("a", "xxxxxxxx.x..", 1.0), entrant("b", "........xx..", 1.0), MEASURES)
    assert (p["both"], p["only_first"], p["only_second"], p["neither"]) == (2, 1, 8, 1)
    assert p["p_value"] == pytest.approx(20 / 512)
    same = paired(entrant("a", "x...", 1.0), entrant("b", "x...", 1.0), MEASURES)
    assert same["p_value"] == 1.0 and same["differences"]["tilt_rms_deg"]["first_better"] == 0.0


def test_differences_count_only_flights_that_both_held():
    rng = np.random.default_rng(0)
    base = rng.normal(5.0, 3.0, 400)
    first, second = base + 0.3 + rng.normal(0, 0.5, 400), base.copy()
    first[7] = 1e6
    d = paired(entrant("a", "......." + "x" + "." * 392, first), entrant("b", "." * 400, second), MEASURES)["differences"]
    low, high = d["tilt_rms_deg"]["interval"]
    assert low < 0.3 < high and high - low == pytest.approx(2 * 1.96 * 0.5 / math.sqrt(399), rel=0.1), "far less than the scatter between flights"
    assert d["tilt_rms_deg"]["first_better"] == pytest.approx(0.274, abs=0.05) and d["apogee"]["first_better"] == pytest.approx(0.726, abs=0.05)


def test_crashed_flights_stay_in_the_bands():
    bands = evaluate._bands([np.full(10, 1.0), np.full(10, 2.0), np.array([3.0, 60.0])])
    assert bands["time"] == [round(0.02 * k, 4) for k in range(10)] and bands["p50"][-1] == 2.0 and bands["p95"][-1] > 50.0
    assert evaluate._bands([np.zeros(0)]) == {}


# --- whole comparisons -------------------------------------------------------------------------------


def specification(*contenders: Contender, **kw) -> EvaluationSpec:
    return EvaluationSpec(**{"vehicle": hopper(), "contenders": list(contenders), "dispersions": CROOKED, "flights": 6, "initial_tilt_deg": 0.0, "max_tilt_deg": 15.0,
                             "estimator": EstimatorSpec(type="noisy"), "seed": 5, **kw})


@pytest.fixture(scope="module")
def flown(eager, tmp_path_factory):  # noqa: F811
    """A comparison and the run that recorded it."""
    spec = specification(Contender(name="pid", controller=GENTLE), Contender(name="none", controller=NoController(), estimator=EstimatorSpec(type="truth")))
    run, comparison = jobs.create_job(RunStore(tmp_path_factory.mktemp("runs")), "evaluate", spec), evaluate.Comparison(spec)
    told = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ember_sim.sim.flight._LOOK_EVERY", 0.0)
        evaluate.record(run, comparison, lambda fraction, text: told.append((fraction, text)))
    return comparison, run, told


def test_contenders_meet_the_same_rockets(flown):
    pid, none = flown[0].entrants
    for a, b in zip(pid.shown, none.shown):
        assert a.parameters == b.parameters
        np.testing.assert_array_equal(a.data["quaternion"][0], b.data["quaternion"][0])
    assert pid.shown[0].parameters == {} and pid.shown[1].parameters.keys() == {"thrust_misalign", "dry_mass_scale"}
    assert [j.outcome for j in pid.judged] == ["held", "held", "lost", "held", "lost", "held"], "those with the most crooked motors"
    assert none.held().tolist() == [True] + [False] * 5 and none.numbers("gimbal_rms_deg").max() == 0.0


def test_the_cause_of_the_losses_is_found(flown):
    """A straight motor would have saved every rocket, a nominal mass none."""
    assert flown[0].causes == {
        "pid": {"examined": [2, 4], "saved_by": [{"parameter": "thrust_misalign", "share": 1.0}]},
        "none": {"examined": [1, 2, 3, 4, 5], "saved_by": [{"parameter": "thrust_misalign", "share": 1.0}]},
    }


def test_a_correction_is_no_cause_because_every_flight_has_it(eager):  # noqa: F811
    """The nominal flight is the one of the rocket that a calibration has found. What varies around that is put back to it, not to the vehicle file."""
    found = {"thrust_scale": {"distribution": "fixed", "low": 0.98}, "dry_mass_scale": {"low": 1.0, "high": 1.04, "nominal": 1.02}}
    spec = specification(Contender(name="none", controller=NoController()), flights=3, dispersions={"parameters": {**CROOKED.model_dump()["parameters"], **found}})
    comparison = evaluate.Comparison(spec)
    assert comparison.varied == ["thrust_misalign", "dry_mass_scale"]
    comparison.entrants[0].judged = [Judged("lost", 1.0, {}, np.zeros(1))] * 3
    mended = comparison._mended(comparison.entrants[0])
    assert (mended.thrust_scale == 0.98).all() and (mended.dry_mass_scale[1::2] == 1.02).all() and (mended.thrust_misalign[::2] == 0.0).all()


def test_looking_into_the_lost_flights_is_part_of_the_work(flown):
    """Seven of twelve flights were lost, and flown again with each of the two parameters mended. So this is 14 of 26 flights."""
    fractions, texts = zip(*flown[2])
    assert list(fractions) == sorted(fractions) and 0.8 < fractions[-1] <= 1.0 and texts[0] == "pid, flights 1 to 6 of 6"
    looking = [fraction for fraction, text in flown[2] if text.endswith("looking into the flights that were lost")]
    assert looking[0] < 0.55 and len(set(looking)) > 10


def test_agrees_with_a_mission_of_the_same_rockets(flown):
    """The same flights by way of the flight analysis, whose summary has the largest tilt."""
    settings = SimulationSpec(stop="apogee", rtol=1e-4, output_rate=50.0)
    rows = run_mission(MissionSpec(vehicle=hopper(), launch=LaunchSpec(mode="pad"), controller=GENTLE, estimator=EstimatorSpec(type="noisy"), dispersions=CROOKED, flights=6,
                                   seed=5, simulation=settings)).rows
    pid = flown[0].entrants[0]
    np.testing.assert_allclose(pid.numbers("tilt_max_deg"), [math.degrees(r["max_tilt"]) for r in rows], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pid.numbers("apogee"), [r["apogee"] for r in rows], rtol=1e-6)


def test_the_run_holds_report_and_pictures(flown):
    comparison, run, _ = flown
    report = json.loads((run.path / "artifacts" / "comparison.json").read_text())
    first = report["contenders"][0]
    assert report["flights"] == 6 and len(report["parameters"]) == 6 and report["parameters"][0] == {}
    assert first["held"]["count"] == 4 and first["held"]["interval"][0] < 4 / 6 < first["held"]["interval"][1]
    assert first["outcomes"] == {"held": 4, "lost": 2} and first["controller"]["kp"] == 0.4 and [c["estimator"] for c in report["contenders"]] == ["noisy", "truth"]
    assert first["numbers"]["drift"]["p50"] == pytest.approx(np.median(report["results"]["pid"]["drift"]), abs=1e-3)
    assert first["tilt"]["time"][-1] == pytest.approx(0.5, abs=0.03) and len(first["tilt"]["p95"]) == len(first["tilt"]["time"])
    assert [(p["first"], p["second"], p["only_first"]) for p in report["pairs"]] == [("pid", "none", 3)]
    summary = comparison.summary()
    assert summary["best"] == "pid" and summary["contenders"]["pid"]["held_rate"] == 4 / 6 and summary["contenders"].keys() == {"pid", "none"}
    assert summary["held_within_deg"] == 15.0, "the limit stands next to what it decides"

    assert run.snapshots() == [0, 1]
    shown = Snapshot.load(run.path / "rollouts" / "0.npz")
    assert shown.position.shape == (len(shown.time), 6, 3) and shown.meta["contender"] == "pid" and shown.outcome.tolist() == [1, 1, 0, 1, 0, 1]
    assert shown.alive[0].all() and shown.channels["tilt"].shape == shown.thrust.shape and shown.thrust.max() > 20.0
    np.testing.assert_allclose(np.linalg.norm(shown.quaternion, axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(shown.position[25, 1], comparison.entrants[0].shown[1].data["position"][np.isclose(comparison.entrants[0].shown[1].time, 0.5)][-1], rtol=1e-5)


def test_starting_tilts_are_spread_evenly_and_leave_the_nominal_flight_alone():
    ep = starts(specification(Contender(name="none", controller=NoController()), flights=20_000, initial_tilt_deg=4.0), CROOKED)
    size = np.degrees(ep.launch_tilt.norm(dim=-1).numpy())
    assert size[0] == 0.0 and 3.9 < size.max() < 4.0 and np.mean(size < 2.0) == pytest.approx(0.25, abs=0.01)
    assert abs(ep.launch_tilt.mean(0)).max() < 1e-3


@pytest.mark.slow
def test_the_job_from_beginning_to_end(eager, tmp_path):  # noqa: F811
    """And the same controller twice gives the same flights to the last bit."""
    twins = [Contender(name="pid", controller=GENTLE), Contender(name="again", controller=GENTLE)]
    run = jobs.create_job(RunStore(tmp_path), "evaluate", specification(*twins, flights=3, initial_tilt_deg=3.0))
    summary = jobs.execute(run)
    assert run.info["status"] == "done" and run.info["summary"]["contenders"].keys() == {"pid", "again"} and summary["flights"] == 3
    results = json.loads((run.path / "artifacts" / "comparison.json").read_text())["results"]
    assert results["pid"] == results["again"] and results["pid"]["tilt_max_deg"][1] > 1.0


@pytest.mark.slow
def test_a_stopped_job_keeps_the_flights_that_all_contenders_have_flown(eager, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(evaluate, "_BATCH", 2)
    run = jobs.create_job(RunStore(tmp_path), "evaluate", specification(Contender(name="none", controller=NoController())))
    monkeypatch.setattr(type(run), "should_stop", lambda self: (self.path / "artifacts" / "comparison.json").exists())
    assert jobs.execute(run)["flights"] == 2 and run.info["status"] == "stopped"


@pytest.mark.skipif(COMPILER is None, reason="needs a C++ compiler")
def test_the_firmware_is_judged_by_its_steering(eager):  # noqa: F811
    """In a flight of its own it is followed down to the ground, because it may open the parachute. Here that would
    blame it for the tumbling of a finless rocket after burnout."""
    contenders = [Contender(name="firmware", controller=FirmwareSpec()), Contender(name="pid", controller=PidSpec())]
    comparison = compare(EvaluationSpec(vehicle=atlas_spec(), contenders=contenders, flights=1, seed=1))
    firmware, pid = (e.judged[0] for e in comparison.entrants)
    assert (firmware.outcome, pid.outcome) == ("held", "held") and len(firmware.history) == len(pid.history)
    assert max(e.numbers["tilt_max_deg"] for e in (firmware, pid)) < 0.5
    # They coast to within some metres: how soon the rocket turns over after burnout depends on a tenth of a degree.
    assert firmware.numbers["apogee"] == pytest.approx(pid.numbers["apogee"], rel=0.1)
    assert comparison.report()["contenders"][0]["controller"]["opens_parachute"] is True, "the report names it as it was given"


def test_mistakes_are_named():
    with pytest.raises(ValueError, match="a name of its own; given are 'a', 'a'"):
        compare(specification(Contender(name="a", controller=GENTLE), Contender(name="a", controller=LqrSpec())))
    with pytest.raises(ValueError, match="contender 'net': 'nowhere.pt' is neither a checkpoint file nor a run"):
        compare(specification(Contender(name="net", controller=PolicySpec(checkpoint="nowhere.pt"))))
    finned = hopper()
    finned.stages[0].motors[0].gimbal = None
    with pytest.raises(ValueError, match="nothing to steer with"):
        compare(specification(Contender(name="a", controller=GENTLE), vehicle=finned))
