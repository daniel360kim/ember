"""The flight computer's code in the simulator, against its main.cpp and against what it should do."""

import copy
import os
import re

import numpy as np
import pytest
import torch
from deploy.altered import altered_firmware, change_main, firmware_with
from deploy.firmware_main import ALTITUDE, CLIMB, NOZZLE, QUAT, RELEASED, SERVO, STATE, Board
from deploy.policies import DT, F64, FIRMWARE, PAD, atlas, exported, guidance, needs_compiler, steady_hand

from ember_sim.control.analysis import loop_analysis
from ember_sim.control.base import NavState, Reference
from ember_sim.control.factory import build_controller
from ember_sim.control.linearize import linearize, steered_window, vertical_flight
from ember_sim.core.math3d import quat_conj, quat_exp, quat_from_euler, quat_log, quat_mul, quat_rotate_inv
from ember_sim.deploy import firmware, native
from ember_sim.deploy.cpp import Surroundings, write_cpp
from ember_sim.deploy.firmware import (
    STATES, FirmwareController, LaunchCheck, activation, check_launch, check_steering, find_firmware, firmware_status, linkage, load_flight_computer,
)
from ember_sim.dynamics.interfaces import NEVER
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import FirmwareSpec, Gimbal, LaunchSpec, PidSpec

G = 9.80665

pytestmark = needs_compiler


def made_up_flight() -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Time, attitude and the readings (T, 7) of a flight that no rocket has flown, but that takes the flight
    computer from launch to landing: a wobbling, rolling boost, coast, a fall and a rest on the ground."""
    t = DT * torch.arange(2600, dtype=F64)[:, None]

    def attitude(t):
        on = torch.sigmoid((t - 0.5) / 0.1) * torch.sigmoid((15.0 - t) / 0.2)
        return quat_from_euler(torch.cat([0.02 + on * 0.06 * torch.sin(3 * t), -0.01 + on * 0.05 * torch.sin(2.2 * t), 0.8 * on * torch.sin(0.4 * t)], dim=-1))

    rate = quat_log(quat_mul(quat_conj(attitude(t - 1e-4)), attitude(t + 1e-4))) / 2e-4
    s = t[:, 0].numpy()
    push = np.select([s < 0.2, s < 3.4, s < 8.0], [G, 42.0 - 6.0 * s, -3.0 + 0.6 * (s - 3.4)], G)
    climb = np.select([s < 0.2, s < 3.4, s < 15.0], [0.0, 10.0 * (s - 0.2), np.maximum(32.0 - 10.0 * (s - 3.4), -6.0)], 0.0)
    force = torch.as_tensor(np.stack([0.3 * np.sin(5 * s), 0.2 * np.cos(4 * s), push], axis=1))
    quat = attitude(t)
    force[:1] = quat_rotate_inv(quat[:1], torch.tensor([[0.0, 0.0, G]], dtype=F64))     # at rest, for the alignment
    rate[:1] = 0.0
    return t, quat, np.hstack([rate.numpy(), force.numpy(), PAD + np.maximum(np.cumsum(climb) * DT, 0.0)[:, None]])


def watch(controller: FirmwareController, t: torch.Tensor, start: torch.Tensor, readings: np.ndarray) -> np.ndarray:
    """Memory (T, n) of a flight computer after each reading. ``start`` is the attitude on the pad."""
    memory, zero, history = controller.initial_memory(1, dtype=F64), torch.zeros(1, 3, dtype=F64), []
    for now, reading in zip(t.split(1), torch.as_tensor(readings).split(1)):
        _, memory = controller(NavState(now, start, reading[:, :3], reading[:, 3:6], reading[:, 6:], zero, zero), None, memory)
        history.append(memory[0].numpy())
    return np.array(history)


@pytest.mark.parametrize("steering", ["pid", pytest.param("policy", marks=pytest.mark.slow)])
def test_it_does_what_main_cpp_does(tmp_path, steering):
    """The firmware's main.cpp boots on a simulated board, waits on the pad, is armed and gets the same readings. An
    exported policy is installed in it as its header says."""
    t, quat, readings = made_up_flight()
    folder = FIRMWARE if steering == "pid" else firmware_with(exported("gru-rate")[2], tmp_path / "firmware")
    log = Board(tmp_path / "board", folder).fly(readings, tick=DT)
    computer = FirmwareController(load_flight_computer(folder), gains=(0.8, 0.1, 0.15), dt=DT, imu_rate=6660.0, baro_rate=50.0)
    settled = torch.as_tensor(np.roll(log[:1, QUAT], -1, axis=1), dtype=F64)
    np.testing.assert_allclose(settled, quat[:1], atol=1e-4)
    ours, at = watch(computer, t, settled, readings), computer.layout

    np.testing.assert_array_equal(ours[:, at["state"]][:, 0], log[:, STATE])
    assert [STATES[int(s)] for s in dict.fromkeys(log[:, STATE])] == ["ARMED", "BOOST", "COAST", "DESCENT", "LANDED"], "APOGEE lasts a millisecond"
    np.testing.assert_allclose(ours[:, at["quat"]], log[:, QUAT], atol=1e-5)
    np.testing.assert_allclose(ours[:, at["slew"]], log[:, NOZZLE], atol=5e-3)      # deg
    np.testing.assert_allclose(ours[:, at["altitude"]][:, 0], log[:, ALTITUDE], atol=0.005)
    np.testing.assert_allclose(ours[:, at["climb"]][:, 0], log[:, CLIMB], atol=0.1)
    steers = np.abs(log[:, NOZZLE]).max(axis=1) > 0
    assert steers.sum() > 300 and np.abs(log[:, NOZZLE]).max() > 1.0
    servo = np.trunc(90.0 + 6.0 * log[:, NOZZLE])
    np.testing.assert_array_equal(log[:, SERVO], servo, err_msg="the servo library cuts off fractions of a degree")

    ordered, first = computer.orders(torch.as_tensor(ours)).recovery[:, 0].numpy(), int(np.argmax(log[:, RELEASED]))
    np.testing.assert_array_equal(ordered < NEVER, log[:, RELEASED] == 1.0, err_msg="the order is the servo that lets the parachute go")
    assert float(t[first - 1]) < ordered[first] <= float(t[first]) and len(set(ordered[first:])) == 1


@pytest.mark.slow
def test_a_policy_flies_before_it_is_installed_as_it_does_afterwards(tmp_path):
    t, quat, readings = made_up_flight()
    policy = exported("gru-rate")[2]
    installed = firmware_with(policy, tmp_path / "firmware")
    before, after = (FirmwareController(library, gains=(0.0, 0.0, 0.0), dt=DT, imu_rate=1660.0, baro_rate=50.0)
                     for library in (load_flight_computer(FIRMWARE, policy), load_flight_computer(installed)))
    flown = [watch(computer, t[:300], quat[:1], readings[:300])[:, computer.layout["slew"]] for computer in (before, after)]
    np.testing.assert_array_equal(*flown)
    assert np.abs(flown[0]).max() > 1.0
    with pytest.raises(native.BuildError, match="has a PolicyController already; export the policy as a class of another name"):
        load_flight_computer(installed, policy)


def test_what_to_change_in_main_cpp_is_told_for_the_one_there_is(tmp_path):
    """That these changes work is what the tests above are about, which make them."""
    policy = exported("gru-rate")[2]
    folder = altered_firmware(tmp_path / "firmware")
    main = (folder / "src" / "main.cpp").read_text().splitlines()
    include, declaration, reset, update = activation(folder, policy)
    assert (include.old, include.new) == (None, '#include "control/policy_controller.h"') and "control/pid_controller.h" in main[include.line - 1]
    assert (declaration.old, declaration.new) == (None, "ctrl::PolicyController g_policy;") and main[declaration.line - 1] == "ctrl::PidController g_controller;"
    assert reset.old == main[reset.line - 1] and reset.new.strip() == "g_policy.Reset();"
    assert update.old == main[update.line - 1] and update.new.strip() == "g_state.gimbal_cmd = g_policy.Update(ci, dt);"

    installed = firmware_with(policy, tmp_path / "installed")
    assert activation(installed, policy) == [], "an export of the same name replaces the files, and that is all"
    second = activation(installed, exported("linear-pid", "SecondController")[2])
    assert [edit.new.strip() for edit in second][1:] == [
        "ctrl::SecondController g_second_controller;", "g_second_controller.Reset();", "g_state.gimbal_cmd = g_second_controller.Update(ci, dt);"]
    change_main(folder, {"g_controller.Update(ci, dt)": "Steer(ci, dt)"})
    with pytest.raises(native.BuildError, match="has been rearranged"):
        activation(folder, policy)


def test_rows_are_flight_computers_of_their_own():
    """Whoever is reordered, copied or restarted goes on as alone, in single precision, too."""
    t, quat, readings = made_up_flight()
    computer = FirmwareController.from_spec(FirmwareSpec(), atlas(), dt=DT)
    alone = watch(computer, t[:80], quat[:1], readings[:80])[-1]
    zero, memory = torch.zeros(3, 3), computer.initial_memory(3, dtype=torch.float32)
    for k in range(80):
        if k == 40:
            memory = memory[[2, 0, 1]].clone()
            memory[1] = 0.0         # switched on again, now in mid-flight
        seen = torch.as_tensor(readings[k], dtype=torch.float32).expand(3, 7)
        nav = NavState(t[k:k + 1].float().expand(3, 1), quat[:1].float().expand(3, 4), seen[:, :3], seen[:, 3:6], seen[:, 6:], zero, zero)
        _, memory = copy.deepcopy(computer)(nav, None, memory)
    np.testing.assert_allclose(memory[0], alone, rtol=1e-5, atol=1e-5)
    assert [computer.timeline(memory, row)[-1][0] for row in range(3)] == ["BOOST"] * 3
    assert computer.timeline(memory, 1) == [("ARMED", pytest.approx(0.4)), ("BOOST", pytest.approx(0.4))]


def test_its_loop_has_the_margins_of_the_pid_and_a_faster_derivative():
    """The firmware takes the difference of tilts one millisecond apart, the simulator's PID ten. A backward difference
    is late by half the time in between."""
    smooth = atlas_with(backlash_deg=0.0)
    ours, theirs = (loop_analysis(smooth, build_controller(spec, smooth, dt=DT), time=2.0, sweep=2) for spec in (PidSpec(), FirmwareSpec()))
    assert ours["stable"] and theirs["stable"]
    assert theirs["gain_reduction_db"] == pytest.approx(ours["gain_reduction_db"], abs=0.2)
    assert 0.0 < theirs["delay_margin"] - ours["delay_margin"] < 0.0045
    policy = write_cpp(steady_hand(), Surroundings(guidance("launch_attitude")), class_name="Pushing")
    board = FirmwareController(load_flight_computer(FIRMWARE, policy), gains=(0.0, 0.0, 0.0), dt=DT, imu_rate=1660.0, baro_rate=50.0)
    with pytest.raises(ValueError, match="analyse the policy itself"):      # the bytes that it remembers have no slope
        loop_analysis(smooth, board, time=2.0, sweep=2)


def test_its_pid_corrects_a_tilt_at_any_roll_angle_as_that_of_the_simulator_does():
    """Nothing on board stops the rocket from rolling."""
    way, roll = (2 * np.pi * torch.rand(2, 16, 1, generator=torch.Generator().manual_seed(1), dtype=F64)).unbind()
    zero, tilt = torch.zeros(16, 3, dtype=F64), np.radians(2.0)
    lean = quat_exp(torch.cat([tilt * torch.cos(way), tilt * torch.sin(way), zero[:, :1]], dim=-1))
    quat = quat_mul(lean, quat_exp(torch.cat([zero[:, :2], roll], dim=-1)))
    nav = NavState(zero[:, :1] + 1.0, quat, zero, zero, zero[:, :1], zero, zero)
    ours, _ = build_controller(PidSpec(ki=0.0), atlas(), dt=DT)(nav, Reference(torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64), zero), zero.new_zeros(16, 5))
    computer = FirmwareController.from_spec(FirmwareSpec(ki=0.0), atlas(), dt=DT)
    memory = computer.initial_memory(16, dtype=F64)
    for k in range(4):      # for its slew limit
        theirs, memory = computer(nav.replace(time=nav.time + k * DT), None, memory)
    ours, theirs = torch.rad2deg(ours.detach()), torch.rad2deg(theirs)
    np.testing.assert_allclose(theirs, ours, atol=0.005)
    np.testing.assert_allclose(ours.norm(dim=-1), 0.8 * 2.0, atol=0.005)


# --- noticing the launch ---------------------------------------------------------------------------------------


def atlas_with(**gimbal):
    spec = atlas().spec.model_copy(deep=True)
    mount = spec.stages[0].motors[0]
    mount.gimbal = mount.gimbal.model_copy(update=gimbal)
    return compile_vehicle(spec, launch=LaunchSpec(mode="pad"))


def test_launch_check_agrees_with_the_thrust_curve(tmp_path):
    """The F15 pushes the Atlas with more than a threshold for 0.1 s if, somewhere, its thrust curve stays above the mass
    times that for so long. Drag is still small then."""
    folder, vehicle = altered_firmware(tmp_path / "firmware", kDefaultAccelThresholdMps2=24, kDefaultHoldS=0.1), atlas()
    motor, mass = vehicle.configurations[0].mounts[0].motor, 0.771
    time = np.arange(0.0, 1.5, 1e-3)
    thrust = np.interp(time, motor.time, motor.thrust)
    longest = lambda share: max(map(len, "".join("x" if felt > 24.0 else " " for felt in share * thrust / mass).split()), default=0)  # noqa: E731
    weakest = next(s for s in np.arange(0.5, 1.5, 0.01) if longest(s) >= 100)
    check = check_launch(vehicle, load_flight_computer(folder))
    assert check.weakest_thrust == pytest.approx(weakest, abs=0.0101) and check.problem is None
    assert check.time == pytest.approx(time[np.argmax(thrust / mass > 24.0)] + 0.1, abs=0.015)


def test_launch_check_warns(tmp_path):
    deaf = check_launch(atlas(), load_flight_computer(altered_firmware(tmp_path / "deaf", kDefaultAccelThresholdMps2=90)))
    assert deaf == LaunchCheck(None, None) and "does not notice the launch of this rocket (even with half as much thrust again)" in deaf.problem
    assert "does not notice the launch of this rocket (it takes 104% of the nominal thrust)" in LaunchCheck(None, 1.04).problem
    assert "only just notices the launch of this rocket (it takes 95% of the nominal thrust)" in LaunchCheck(0.4, 0.95).problem
    assert LaunchCheck(0.3, 0.6).problem is None


# --- pushing back --------------------------------------------------------------------------------------------------


def test_a_lean_to_any_side_is_pushed_back():
    """By the PID, and by a policy only if it has learned to. The signs are those of pid_controller.h: a nozzle angle x_deg
    turns the rocket about +y, which is a lean toward +x, and y_deg about +x, a lean toward -y."""
    pid = check_steering(atlas(), FirmwareController.from_spec(FirmwareSpec(ki=0.0), atlas(), dt=DT))
    assert [a.toward for a in pid] == ["+x", "-x", "+y", "-y"]
    np.testing.assert_allclose([(a.x_deg, a.y_deg) for a in pid], 2.4 * np.array([(-1, 0), (1, 0), (0, 1), (0, -1)]), atol=0.01)
    model = linearize(atlas().plant, vertical_flight(atlas(), [float(np.mean(steered_window(atlas())))]))
    np.testing.assert_allclose([a.turn for a in pid], -np.radians(2.4) * model.authority()[0].mean(), rtol=0.03)

    def policy(gain: float) -> list[float]:
        code = write_cpp(steady_hand(gain=gain), Surroundings(guidance("launch_attitude")), class_name="Pushing")
        computer = FirmwareController(load_flight_computer(FIRMWARE, code), gains=(0.0, 0.0, 0.0), dt=DT, imu_rate=1660.0, baro_rate=50.0)
        return [a.turn for a in check_steering(atlas(), computer)]

    pushed = np.array([a.turn for a in pid]) * np.tanh(2.4 / 5.0) / (2.4 / 5.0)     # less for the tanh at the end of a network
    np.testing.assert_allclose(policy(0.8), pushed, rtol=0.01, err_msg="also if it holds the attitude it had at the launch")
    np.testing.assert_allclose(policy(-0.8), -pushed, rtol=0.01, err_msg="a policy that pushes the rocket over is found out")


# --- the linkage --------------------------------------------------------------------------------------------------------


def test_the_flight_computer_can_make_up_for_a_linkage_that_is_off(tmp_path):
    """With the new settings the nozzle, which is as the vehicle file says, goes where the firmware wants it."""
    assert linkage(atlas().gimbal, FIRMWARE) is None
    gimbal = Gimbal(pivot=0.07, zero_deg=(0.5, -0.3), travel=(1.12, 0.94))
    folder = altered_firmware(tmp_path / "firmware")
    change = linkage(gimbal, folder)
    header = folder / firmware.LINKAGE
    lines = header.read_text().splitlines()
    assert lines[change.line - 1] == change.old == "  AxisCal cal_x_{}, cal_y_{};"

    settings = [[float(v.rstrip("f")) for v in axis.split(", ")] for axis in re.findall(r"\{(.*?)\}", change.new)]
    wanted = np.array([[0.0, 0.0], [2.0, -1.0], [-4.0, 3.0]])                   # x_deg and y_deg
    servo = np.column_stack([center + sign * wanted[:, k] * ratio for k, (center, ratio, sign) in enumerate(settings)])
    told = (servo - 90.0) / 6.0                                                 # what the settings so far would have been asked for
    thrust = np.array(gimbal.zero_deg) + np.array(gimbal.travel) * told * [-1.0, 1.0]
    np.testing.assert_allclose(thrust * [-1.0, 1.0], wanted, atol=0.005)

    header.write_text(header.read_text().replace(change.old, change.new))
    again = linkage(Gimbal(pivot=0.07, zero_deg=(0.0, 0.1), travel=(1.0, 1.0)), folder)
    assert again.old == change.new and again.new.startswith(change.new.split(", cal_y_")[0]), "what is there already counts, and x stays"
    header.write_text(header.read_text().replace("cal_x_", "calibration_x_"))
    with pytest.raises(native.BuildError, match="has been rearranged"):
        linkage(gimbal, folder)


# --- finding and building -------------------------------------------------------------------------------------------


def test_the_firmware_is_found_and_its_absence_explained(tmp_path, monkeypatch):
    assert find_firmware() == FIRMWARE == find_firmware(FIRMWARE)
    assert firmware_status().problem is None and firmware_status().source == str(FIRMWARE)
    with pytest.raises(FileNotFoundError, match="has no src.control.controller.h"):
        find_firmware(tmp_path)
    status = firmware_status(tmp_path)
    assert status.source is None and "is not the firmware" in status.problem
    monkeypatch.setattr(firmware, "find_compiler", lambda: None)
    monkeypatch.setattr(native, "find_compiler", lambda: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    status = firmware_status()
    assert status.source == str(FIRMWARE) and status.compiler is None and "install g++" in status.problem


def test_what_somebody_changes_in_main_cpp_flies(tmp_path):
    """Its text is compiled, not a copy of what it once was."""
    t, quat, readings = made_up_flight()
    folder = altered_firmware(tmp_path / "firmware")
    change_main(folder, {"return s == proto::FlightState::kBoost || s == proto::FlightState::kCoast;": "return false;"})
    computer = FirmwareController.from_spec(FirmwareSpec(source=str(folder)), atlas(), dt=DT)
    history = watch(computer, t[:200], quat[:1], readings[:200])
    assert STATES[int(history[-1, computer.layout["state"]][0])] == "BOOST" and not history[:, computer.layout["slew"]].any()


@pytest.mark.parametrize("old, new, complaint", [
    ("g_fsm.Update(in, dt);", "g_fsm.Update(in, dt + g_new);", "g_new.*needs a stand-in"),
    ("g_fsm.Update(in, dt);", "static int s_count = 0;\n    g_fsm.Update(in, dt);", "'static int s_count = 0;'.*Put it into g_state"),
    ("if (g_imu_drdy) {", "if (g_imu_drdy && g_state.imu_ok) {", "has been rearranged.*_CUTS"),
    ("gyro_rps, g_state.gyro_mag);\n  }\n", "gyro_rps, g_state.gyro_mag);\n  } else {\n    g_state.vz_mps = 0.0f;\n  }\n", "else"),
])
def test_changes_to_main_cpp_that_cannot_fly_are_not_ignored(tmp_path, old, new, complaint):
    folder = altered_firmware(tmp_path / "firmware")
    change_main(folder, {old: new})
    with pytest.raises(native.BuildError, match=complaint):
        load_flight_computer(folder)


def test_libraries_are_kept_until_something_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "include").mkdir()
    header = tmp_path / "include" / "answer.h"
    build = lambda: native.build_library("t", {"t.cpp": '#include "answer.h"\nextern "C" int answer() { return ANSWER; }'}, include=(tmp_path / "include",))  # noqa: E731
    header.write_text("#define ANSWER 42")
    first = build()
    assert first.functions.answer() == 42 and build().path == first.path and copy.deepcopy(first) is first
    header.write_text("#define ANSWER 43")
    assert build().functions.answer() == 43
    header.write_text("#define ANSWER nonsense")
    with pytest.raises(native.BuildError, match="nonsense"):
        build()
    assert len(list(first.path.parent.iterdir())) == 2, "nothing is left behind"
    if os.name == "nt":
        return      # who may write to a folder is not a matter of mode bits there
    first.path.parent.chmod(0o777)
    with pytest.raises(native.BuildError, match="chmod go-w"):
        build()
