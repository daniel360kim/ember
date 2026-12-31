"""The C++ of a policy: it compiles without a warning, and does what the policy does."""

import os
import re
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch
from deploy.policies import DT, F64, FIRMWARE, KINDS, MEASURED, PAD, START, atlas, exported, guidance, needs_compiler, policy_of, steady_hand

from ember_sim.control.base import NavState, ZeroController
from ember_sim.core.math3d import quat_exp
from ember_sim.core.params import EpisodeParams
from ember_sim.deploy import native
from ember_sim.deploy.convention import ctrl_input
from ember_sim.deploy.cpp import NotExportable, Surroundings, write_cpp
from ember_sim.deploy.cpp_code import number
from ember_sim.deploy.firmware import FirmwareController, load_flight_computer
from ember_sim.deploy.parity import CompiledPolicy, compare, random_recording
from ember_sim.learn.policy import LandingBurn, MountFacts, PolicyInterface
from ember_sim.spec import PolicyNetSpec

STRICT = ("-Wall", "-Wextra", "-Werror", "-pedantic", "-Wshadow", "-Wconversion", "-Wdouble-promotion", "-fno-exceptions", "-fno-rtti")
CLANG_FORMAT = shutil.which("clang-format")


def compiled(source, dt=DT) -> CompiledPolicy:
    return CompiledPolicy(source, FIRMWARE, dt=dt, pad_altitude=PAD)


def reading(turn=(0.0, 0.0, 0.0), rate=(0.0, 0.0, 0.0)) -> np.ndarray:
    """``ctrl::CtrlInput`` of a rocket turned by a rotation vector (rad) that turns at ``rate`` (rad/s)."""
    turn, rate, zero = torch.tensor([turn], dtype=F64), torch.tensor([rate], dtype=F64), torch.zeros(1, 3, dtype=F64)
    return ctrl_input(NavState(zero[:, :1], quat_exp(turn), rate, zero, zero[:, :1], zero, zero))


class Caller:
    """Calls ``Update()`` with times of its own."""

    def __init__(self, controller: CompiledPolicy):
        self.controller, self.memory = controller, np.zeros((1, controller.memory_size), np.uint8)

    def __call__(self, seen: np.ndarray, dt: float = 1e-3) -> np.ndarray:
        gimbal = np.empty((1, 2), np.float32)
        self.controller.update(seen, dt, self.memory, gimbal)
        return gimbal[0]


# --- same as in Python ---------------------------------------------------------------------------------


@needs_compiler
@pytest.mark.parametrize("kind", KINDS)
def test_code_compiles_without_a_warning_and_computes_the_same(kind, monkeypatch):
    """On 20 000 random readings in sequences of 40, so that everything a policy remembers takes part."""
    monkeypatch.setattr(native, "_FLAGS", (*native._FLAGS, *STRICT))
    policy, course, source = exported(kind)
    limit = policy.interface.facts.gimbal_limit
    difference = compare(policy, compiled(source), random_recording(), course, limit=limit, start_time=START)
    assert difference.states == 20480 and difference.command_deg > 0.5
    assert difference.largest_deg < 1e-3, "single precision leaves a ten thousandth of a degree at most"
    late = compare(policy, compiled(source), random_recording(rows=64), course, limit=limit, start_time=START + 0.05)
    assert (late.largest_deg > 1e-3) == source.header.count("elapsed_us"), "a clock that is off should show in those policies that look at it"


@pytest.mark.slow
@needs_compiler
@pytest.mark.parametrize("kind", KINDS)
def test_code_is_clean_under_the_sanitizers(kind, tmp_path):
    """No undefined behaviour, no access beyond an array, no float that turns into a number it cannot hold."""
    policy, course, source = exported(kind)
    seen = np.concatenate([ctrl_input(nav, PAD) for nav in random_recording(rows=8, ticks=60)])
    seen[100] = np.nan
    seen.tofile(tmp_path / "readings")
    for name, text in source.files.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "main.cpp").write_text("""
        #include <cstdio>
        #include "policy_controller.h"
        int main(int, char** argv) {
          ctrl::PolicyController policy;
          ctrl::CtrlInput in;
          std::FILE* file = std::fopen(argv[1], "rb");
          while (std::fread(&in, sizeof(in), 1, file) == 1) {
            const ctrl::GimbalCmd c = policy.Update(in, 0.01f);
            std::printf("%.9g %.9g\\n", static_cast<double>(c.x_deg), static_cast<double>(c.y_deg));
          }
          policy.Reset();
          return std::fclose(file);
        }""")
    program = native.compile_cpp([tmp_path / "main.cpp", tmp_path / "policy_controller.cpp"], tmp_path / "program", include=(tmp_path, FIRMWARE / "src" / "control"),
                                 flags=("-std=c++17", "-O1", "-g", "-fsanitize=address,undefined,float-cast-overflow", "-fno-sanitize-recover=all"))
    run = subprocess.run([program, tmp_path / "readings"], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[:2000]
    commands = np.array([line.split() for line in run.stdout.splitlines()], float)
    assert commands.shape == (480, 2) and np.isfinite(commands).all() and np.abs(commands).max() <= 5.0


@pytest.mark.skipif(CLANG_FORMAT is None or os.name == "nt", reason="needs clang-format, and line ends as in the repository")
def test_code_is_formatted_like_the_firmware(tmp_path):
    files = []
    for k, kind in enumerate(KINDS):
        for name, text in exported(kind, f"Policy{k}Controller")[2].files.items():      # as long as the usual name
            files.append(tmp_path / name)
            files[-1].write_text(text)
    run = subprocess.run([CLANG_FORMAT, "--dry-run", "--Werror", f"--style=file:{FIRMWARE / '.clang-format'}", *files], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[:2000]
    assert sorted(f.name for f in files)[0] == "policy0_controller.cpp"


@pytest.mark.parametrize("kind", KINDS)
def test_code_has_no_heap_no_exceptions_and_no_doubles(kind):
    _, _, source = exported(kind)
    code = re.sub(r"//.*", "", source.header + source.source)
    assert not re.search(r"\b(new|malloc|throw|double|vector|string|virtual|static(?! constexpr|_))\b", code)
    literals = re.findall(r"(?<![\w.])\d+\.\d*(?:e[+-]?\d+)?\w?", code) + re.findall(r"(?<![\w.])\d+e[+-]?\d+\w?", code)
    assert literals and all(v.endswith("f") for v in literals)


def test_numbers_survive_as_text():
    values = np.concatenate([np.float32([0.1, -0.0, 1e-30, 3.4e38, 1 / 3, 16777217, 5]), np.random.default_rng(0).normal(size=200).astype(np.float32)])
    assert all(np.float32(number(v).removesuffix("f")) == v for v in values)
    assert number(5) == "5.0f" and number(1e-5) == "1e-05f"


# --- conventions ------------------------------------------------------------------------------------------


@needs_compiler
def test_signs_are_those_of_the_controller_in_the_firmware():
    """The firmware's own PID, with nothing but a proportional gain, against a policy that is a proportional controller:
    a small tilt without roll has to give the same ``x_deg`` and ``y_deg``."""
    policy = Caller(compiled(write_cpp(steady_hand(damping=0.0), Surroundings(guidance("vertical")))))
    pid = FirmwareController(load_flight_computer(FIRMWARE), gains=(0.8, 0.0, 0.0), dt=DT, imu_rate=1000.0, baro_rate=50.0)
    for turn in ([0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [-0.006, 0.008, 0.0]):
        memory, zero = pid.initial_memory(1, dtype=F64), torch.zeros(1, 3, dtype=F64)
        for time in (1.0, 1.01, 1.02):      # in mid-flight, so that it steers, and long enough for its slew limit
            nav = NavState(zero[:, :1] + time, quat_exp(torch.tensor([turn], dtype=F64)), zero, zero, zero[:, :1], zero, zero)
            _, memory = pid(nav, None, memory)
        policy.memory[:] = 0
        theirs = memory[0, pid.layout["slew"]].numpy()
        np.testing.assert_allclose(policy(reading(turn)), theirs, atol=0.004)
        assert np.abs(theirs).max() > 0.3


@needs_compiler
def test_the_push_rights_the_rocket_of_the_simulator():
    controller = compiled(write_cpp(steady_hand(), Surroundings(guidance("vertical"))))
    plant, zero = atlas().plant, torch.zeros(4, 3, dtype=F64)
    turn = torch.tensor([[0.05, 0, 0], [0, 0.05, 0], [-0.05, 0, 0], [0, -0.05, 0]], dtype=F64)
    nav = NavState(zero[:, :1], quat_exp(turn), zero, zero, zero[:, :1], zero, zero)
    command, _ = controller(nav, None, controller.initial_memory(4, dtype=F64))
    x, ctx = plant.layout.zeros(4, dtype=F64), plant.context(EpisodeParams.nominal(4, dtype=F64), ignite=True)
    x[:, 3:7], x[:, 13:15] = nav.quat, command
    spin = plant.evaluate(torch.ones(4, 1, dtype=F64), x, command, ctx.replace(on_rail=0 * ctx.on_rail)).omega_dot
    assert ((spin * turn).sum(-1) < -0.1).all()


# --- time ----------------------------------------------------------------------------------------------------


@needs_compiler
def test_network_runs_at_its_own_rate_and_holds_in_between():
    update = Caller(compiled(write_cpp(steady_hand(), Surroundings(guidance("vertical")))))
    tilts = 0.02 * np.arange(1, 101)
    given = np.array([update(reading((tilt, 0.0, 0.0)))[1] for tilt in tilts])
    changes = np.flatnonzero(np.diff(given)) + 1
    np.testing.assert_array_equal(changes, np.arange(10, 100, 10)[: len(changes)])
    assert len(changes) >= 3 and given[0] < 0.0, "the first call runs the network at once"


@needs_compiler
def test_uneven_calls_keep_the_average_rate_and_a_gap_does_not_queue_up_runs():
    policy = policy_of(PolicyNetSpec(type="linear", observations=["time"]))
    controller = compiled(write_cpp(policy, Surroundings(guidance("vertical"), 0.0)))
    rng, update = np.random.default_rng(0), Caller(controller)
    calls = rng.uniform(1.0e-3, 1.3e-3, 4000)       # what loop() does with its timer
    given = np.array([update(reading(), dt)[0] for dt in calls])
    runs = 1 + np.count_nonzero(np.diff(given))
    assert runs == pytest.approx(calls.sum() / DT, abs=2)
    after_gap = update(reading(), 0.5)
    held = [update(reading(), 1e-3) for _ in range(9)]
    assert all(np.array_equal(after_gap, h) for h in held) and not np.array_equal(after_gap, update(reading(), 1e-3))


@needs_compiler
def test_clock_starts_when_the_launch_has_been_detected():
    policy = policy_of(PolicyNetSpec(type="linear", observations=["time"]))
    controller = compiled(write_cpp(policy, Surroundings(guidance("vertical"), 0.46)))
    recording = [NavState(torch.zeros(1, 1, dtype=F64), torch.tensor([[0, 0, 0, 1.0]], dtype=F64), *[torch.zeros(1, n, dtype=F64) for n in (3, 3, 1, 3, 3)])] * 300
    limit = policy.interface.facts.gimbal_limit
    assert compare(policy, controller, recording, guidance("vertical"), limit=limit, start_time=0.46).largest_deg < 1e-5
    assert compare(policy, controller, recording, guidance("vertical"), limit=limit, start_time=0.0).largest_deg > 1e-3


# --- when something is wrong --------------------------------------------------------------------------------------


@needs_compiler
def test_a_reading_that_is_no_number_is_skipped():
    """The nozzle waits, and afterwards everything goes on as if the broken reading had never come."""
    spec = PolicyNetSpec(type="gru", hidden=[8], history=2, observations=[name for name in MEASURED if name not in ("time", "burn_fraction")])
    controller = compiled(write_cpp(policy_of(spec), Surroundings(guidance("vertical"), pad_altitude=PAD)))
    broken, whole = Caller(controller), Caller(controller)
    first, *more = (ctrl_input(nav, PAD) for nav in random_recording(rows=1, ticks=4))
    last = broken(first, DT), whole(first, DT)
    np.testing.assert_array_equal(*last)
    for column in range(12):
        bad = first.copy()
        bad[0, column] = [np.nan, np.inf, -np.inf][column % 3]
        np.testing.assert_array_equal(broken(bad, DT), last[0])
    for seen in more:
        np.testing.assert_array_equal(broken(seen, DT), whole(seen, DT))


def refused(spec: PolicyNetSpec, course: str = "vertical", **known) -> str:
    with pytest.raises(NotExportable) as e:
        write_cpp(policy_of(spec), Surroundings(guidance(course), **known))
    return str(e.value)


def test_what_the_flight_computer_cannot_do_is_refused_by_name():
    assert "sees velocity and position, which the flight computer cannot measure" in refused(PolicyNetSpec(observations=["velocity", "position"]))
    assert "return to the pad" in refused(PolicyNetSpec(), "return_to_pad")
    assert "pass the vehicle" in refused(PolicyNetSpec(observations=["burn_fraction"]))
    assert "centre of mass" in refused(PolicyNetSpec(observations=["altitude"]), start_time=0.4)
    with pytest.raises(NotExportable, match="trained at 2000 Hz"):
        write_cpp(policy_of(PolicyNetSpec(), dt=0.0005), Surroundings(guidance("vertical")))
    with pytest.raises(ValueError, match="cannot be the name"):
        write_cpp(policy_of(PolicyNetSpec()), Surroundings(guidance("vertical")), class_name="my policy")

    failed = policy_of(PolicyNetSpec())
    failed.actor.head.bias.data[0] = torch.nan
    with pytest.raises(NotExportable, match="not finite"):
        write_cpp(failed, Surroundings(guidance("vertical")))

    class Oracle(ZeroController):
        pass

    corrected = policy_of(KINDS["linear-pid"][0])
    corrected.interface.actions.base = Oracle()
    with pytest.raises(NotExportable, match="corrects a Oracle, of which there is no C\\+\\+ version"):
        write_cpp(corrected, Surroundings(guidance("vertical"), START))


def test_a_policy_that_steers_a_polar_mount_is_refused():
    policy = policy_of(PolicyNetSpec())
    facts = replace(policy.interface.facts, mount=MountFacts(0.0, -1.5, 1.4, 7.0, 0.004, 0.35))
    policy.interface = PolicyInterface(PolicyNetSpec(action="mount"), facts)
    with pytest.raises(NotExportable, match="steers the mount itself"):
        write_cpp(policy, Surroundings(guidance("vertical")))


def test_a_policy_that_lands_is_refused():
    policy = policy_of(PolicyNetSpec())
    facts = replace(policy.interface.facts, landing=LandingBurn((0.0, 10.0), (0.0, 8.0), 0.4))
    policy.interface = PolicyInterface(policy.interface.spec, facts)
    with pytest.raises(NotExportable, match="lights a landing motor"):
        write_cpp(policy, Surroundings(guidance("vertical")))
