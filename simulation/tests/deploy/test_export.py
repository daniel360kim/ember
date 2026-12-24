"""From a training run to files, the report about them, and into the firmware."""

import functools
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from deploy.altered import altered_firmware, change_main
from deploy.policies import DT, atlas, atlas_spec, needs_compiler, policy_of, steady_hand

from ember_sim.cli import main
from ember_sim.deploy import cpp_code, export
from ember_sim.deploy.cpp import NotExportable
from ember_sim.deploy.export import ExportError, Trained, export_policy, install, load_trained
from ember_sim.deploy.parity import flight_recording, random_recording
from ember_sim.learn.policy import save_policy
from ember_sim.runs import RunStore, json_safe
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import AscentTask, AttitudeKnot, EstimatorSpec, GuidanceSpec, LaunchSpec, PidSpec, PolicyNetSpec, TrainingSpec


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "runs")


@pytest.fixture
def firmware(tmp_path):
    return altered_firmware(tmp_path / "firmware")


@pytest.fixture
def quick(monkeypatch):
    """A few readings, which are enough to see that an export is compared on them."""
    monkeypatch.setattr(export, "flight_recording", functools.partial(flight_recording, rows=4, ticks=12))
    monkeypatch.setattr(export, "random_recording", functools.partial(random_recording, rows=32, ticks=10))


def training_run(store, policy, **training):
    """What a training leaves behind."""
    spec = TrainingSpec(name="steady hand", vehicle=atlas_spec(), policy=policy.interface.spec, **training)
    run = store.create("train", spec.name, spec)
    save_policy(run.file("checkpoints", "best.pt"), policy)
    return run


def known(policy, tmp_path) -> Trained:
    """A policy as it comes from a run, without the time it takes to build the vehicle again."""
    return Trained(policy, tmp_path / "best.pt", None, TrainingSpec(vehicle=atlas_spec()), atlas())


# --- exporting ---------------------------------------------------------------------------------------------


@needs_compiler
def test_a_run_becomes_code_with_its_history_on_top(store, quick):
    guide = GuidanceSpec(type="attitude_profile", profile=[AttitudeKnot(time=0.0), AttitudeKnot(time=2.0, tilt_deg=5.0)])
    run = training_run(store, steady_hand(), task=AscentTask(guidance=guide), estimator=EstimatorSpec(type="noisy"))
    result = export_policy(run.id, store=store)
    header, source = (result.files[name].decode() for name in ("policy_controller.h", "policy_controller.cpp"))
    for text in (run.id, "steady hand", "best.pt", "Atlas", "attitude_error, body_rate", "attitude profile", "100 Hz", "48 readings of", "320 random readings"):
        assert text in header, text
    assert max(map(len, header.splitlines())) <= 100 and "kProfileLean" in source

    report = json.loads(json.dumps(result.report, allow_nan=False))
    assert report["policy"]["run"] == run.id and report["rate"] == pytest.approx(100.0) and report["target"] == "cpp"
    assert report["parity"]["flights"]["states"] == 48 and 0 < report["parity"]["flights"]["largest_deg"] < 1e-3
    assert report["parity"]["flights"]["sequences"] == 4 and report["parity"]["random"]["sequences"] == 32
    assert 0.1 < report["launch"]["time"] < 1.0 or report["launch"]["time"] is None
    assert any("trained on the estimator 'noisy'" in note for note in report["notes"]) and any("gyro as it comes" in note for note in report["notes"])


def test_cost_follows_the_stated_rule(tmp_path, quick, monkeypatch):
    monkeypatch.setattr(export, "find_compiler", lambda: None)
    cost = export_policy(known(policy_of(PolicyNetSpec(hidden=[64, 64], observations=["attitude_error", "body_rate"])), tmp_path)).report["cost"]
    constants, multiply_adds, tanhs = (5 + 1) * 64 + (64 + 1) * 64 + (64 + 1) * 2, (5 + 64 + 2) * 64, 64 + 64 + 2
    assert cost["flash"] == 4 * constants + 3000 and cost["ram"] == 4 * constants + 4 * 128 + 20
    assert cost["operations"] == 2 * multiply_adds + 30 * tanhs
    assert cost["time"] == pytest.approx((6 * multiply_adds + 200 * tanhs) / 600e6) and cost["load"] == pytest.approx(cost["time"] / DT)


@pytest.mark.parametrize("target, file", [("onnx", "policy.onnx"), ("torchscript", "policy.pt")])
def test_other_targets_need_no_firmware(tmp_path, quick, monkeypatch, target, file):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(export, "find_firmware", lambda source: pytest.fail("nobody should look for it"))
    result = export_policy(known(steady_hand(), tmp_path), target)
    assert list(result.files) == [file] and result.report["parity"]["flights"]["largest_deg"] < 1e-3
    assert result.report["interface"]["inputs"] == ["quat", "omega", "memory"] and result.report["cost"] is None
    json.dumps(json_safe(result.report), allow_nan=False)


@needs_compiler
def test_a_checkpoint_without_a_run_is_exported_as_far_as_it_is_known(tmp_path, quick):
    save_policy(tmp_path / "found.pt", steady_hand())
    alone = export_policy(tmp_path / "found.pt")
    assert set(alone.report["parity"]) == {"random"} and alone.report["launch"] is None
    assert any("Nobody knows which vehicle" in note for note in alone.report["notes"])
    assert set(export_policy(tmp_path / "found.pt", vehicle=atlas_spec()).report["parity"]) == {"flights", "random"}

    timed = policy_of(PolicyNetSpec(observations=["attitude_error", "altitude", "time"]))
    save_policy(tmp_path / "timed.pt", timed)
    with pytest.raises(NotExportable, match="pass the vehicle"):
        export_policy(tmp_path / "timed.pt")
    source = export_policy(tmp_path / "timed.pt", vehicle=atlas_spec()).cpp.source
    assert "kPadAltitude = 0.385" in source and "kStartTime" in source


def test_a_residual_policy_gets_its_base_from_the_run(store):
    run = training_run(store, policy_of(PolicyNetSpec(hidden=[8], action="residual", residual_base=PidSpec(kp=0.7))))
    trained = load_trained(run.id, store=store)
    assert trained.policy.interface.actions.base.kp.item() == 0.7 and trained.about()["commands"] == "correction to the pid controller"
    assert trained.run.id == run.id and trained.vehicle.spec.name == "Atlas"


def test_the_report_says_where_the_files_go(tmp_path, quick, firmware, monkeypatch):
    monkeypatch.setattr(export, "find_compiler", lambda: None)
    result = export_policy(known(steady_hand(), tmp_path), firmware=firmware)
    told = result.report["install"]
    assert told["folder"] == str(firmware / "src" / "control") and told["existing"] == []
    assert [edit["new"].strip() for edit in told["edits"]][:2] == ['#include "control/policy_controller.h"', "ctrl::PolicyController g_policy;"]
    (firmware / "src" / "control" / "policy_controller.h").write_bytes(result.files["policy_controller.h"])
    assert export_policy(known(steady_hand(), tmp_path), firmware=firmware).report["install"]["existing"] == ["policy_controller.h"]
    change_main(firmware, {"g_controller.Update(ci, dt)": "Steer(ci, dt)"})
    assert export_policy(known(steady_hand(), tmp_path), firmware=firmware).report["install"]["edits"] is None


@needs_compiler
def test_a_policy_on_board_is_the_exported_code(store, quick, firmware):
    """Without the words on top, and for the rocket it flies on, not the one of its training."""
    run = training_run(store, policy_of(PolicyNetSpec(observations=["attitude_error", "altitude", "time"])))
    code = export.code_on_board(run.id, atlas(), firmware, store=store)
    told = export_policy(run.id, store=store, firmware=firmware, class_name=code.class_name).cpp
    assert code.source == told.source and code.numbers == told.numbers and run.id not in code.header
    longer = atlas_spec()
    longer.stages[0].body[1].length += 0.3
    assert "kPadAltitude = 0.385" in code.source
    assert "kPadAltitude = 0.385" not in export.code_on_board(run.id, compile_vehicle(longer, launch=LaunchSpec(mode="pad")), firmware, store=store).source


@needs_compiler
def test_changes_in_progress_in_the_firmware_do_not_keep_a_policy_from_being_exported(tmp_path, quick, firmware):
    change_main(firmware, {"g_controller.Update(ci, dt)": "g_policy.Update(ci, dt)"})
    report = export_policy(known(steady_hand(), tmp_path), firmware=firmware).report
    assert report["launch"] is None and report["parity"]["flights"]["largest_deg"] < 1e-3
    assert "Nobody has checked whether the flight computer notices the launch" in report["notes"][0] and "g_policy" in report["notes"][0]


@needs_compiler
def test_code_that_computes_something_else_is_not_handed_out(tmp_path, quick, monkeypatch):
    monkeypatch.setitem(cpp_code.HELPERS, "Tanh", cpp_code.HELPERS["Tanh"].replace("std::tanh(x)", "std::tanh(1.01f * x)"))
    with pytest.raises(ExportError, match="degrees away from those of the original, so nothing was written"):
        export_policy(known(steady_hand(), tmp_path))


# --- installing ------------------------------------------------------------------------------------------------


@needs_compiler
def test_installing_adds_two_files_and_replaces_only_its_own(tmp_path, quick, firmware):
    folder = firmware / "src" / "control"
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    first = export_policy(known(steady_hand(), tmp_path))
    second = replace(first, files={name: data + b"// better\n" for name, data in first.files.items()})
    paths = install(first, firmware)
    assert paths == [folder / "policy_controller.h", folder / "policy_controller.cpp"]
    with pytest.raises(FileExistsError, match="--force"):
        install(second, firmware)
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before | first.files
    install(second, firmware, force=True)
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before | second.files

    with pytest.raises(FileExistsError, match="not written by Ember"):
        install(replace(first, files={name.replace("policy", "pid"): data for name, data in first.files.items()}), firmware, force=True)
    assert (folder / "pid_controller.cpp").read_bytes() == before["pid_controller.cpp"]


def test_only_checked_code_is_installed(tmp_path, quick, firmware, monkeypatch):
    pytest.importorskip("onnxruntime")
    with pytest.raises(ExportError, match="runs C\\+\\+, not onnx"):
        install(export_policy(known(steady_hand(), tmp_path), "onnx"), firmware)
    monkeypatch.setattr(export, "find_compiler", lambda: None)
    unchecked = export_policy(known(steady_hand(), tmp_path))
    assert unchecked.report["parity"] is None and "nobody has compared" in unchecked.report["notes"][0]
    assert "not compared with PyTorch" in unchecked.files["policy_controller.h"].decode()
    with pytest.raises(ExportError, match="has not been compared"):
        install(unchecked, firmware)
    assert not (firmware / "src" / "control" / "policy_controller.h").exists()


# --- the command line ---------------------------------------------------------------------------------------------


@needs_compiler
def test_command_line(store, quick, firmware, tmp_path, capsys):
    run = training_run(store, steady_hand())
    out = ["--runs", str(store.root), "-o", str(tmp_path / "out")]
    assert main(["export", "steady", "--name", "SteadyController", *out]) == 0
    printed = capsys.readouterr().out
    assert "steady_controller.h" in printed and "flights" in printed and "of the processor" in printed
    assert run.id in (tmp_path / "out" / "steady_controller.h").read_text()
    assert main(["export", run.id, "--name", "SteadyController", *out]) == 1
    assert "--force" in capsys.readouterr().err
    assert main(["export", run.id, "--name", "SteadyController", "--force", *out]) == 0

    assert main(["export", run.id, "--install", "--firmware", str(firmware), *out]) == 0
    assert (firmware / "src" / "control" / "policy_controller.cpp").is_file() and not (tmp_path / "out" / "policy_controller.h").exists()
    assert "policy_controller.h says what to change in main.cpp" in capsys.readouterr().out
    save_policy(tmp_path / "blind.pt", policy_of(PolicyNetSpec(observations=["position"])))
    assert main(["export", str(tmp_path / "blind.pt"), *out]) == 1
    assert "cannot measure" in capsys.readouterr().err
    assert main(["export", "nothing", *out]) == 1


# --- the real thing ---------------------------------------------------------------------------------------------------


@pytest.mark.slow
@needs_compiler
def test_full_comparison_covers_the_flight(tmp_path):
    """Twenty thousand readings of closed-loop flights, and the policy really steers in them."""
    result = export_policy(known(steady_hand(), tmp_path))
    flights = result.report["parity"]["flights"]
    assert flights["states"] == 21760 and flights["largest_deg"] < 1e-4 and flights["command_deg"] > 0.3
    recording = flight_recording(steady_hand(), known(steady_hand(), tmp_path).flights(), atlas(), rows=16)
    final = recording[-1].quat
    tilt = torch.rad2deg(2 * torch.asin(final[:, :2].norm(dim=-1)))
    assert float(tilt.median()) < 10.0 and np.isfinite(tilt.numpy()).all()
