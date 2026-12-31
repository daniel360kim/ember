"""The station with the simulated board: connection, commands, rules, and what the operator is told."""

from __future__ import annotations

import math
import time

import pytest

from ember_gs.core import station as station_module
from ember_gs.core.commander import Refused
from ember_gs.core.ports import Port
from ember_gs.core.transport import ReplayTransport, SimTransport, TransportError
from ember_gs_sim.board import SimBoard

from .conftest import QuickSim, connect, fly, ok, refused, texts, wait


def check(station, id: str) -> dict:
    return next(entry for entry in station.view()["checks"]["auto"] if entry["id"] == id)


# --- connection ---------------------------------------------------------------------------------------------------------


def test_meets_the_board_by_itself(connected):
    view = connected.view()
    assert (view["link"]["status"], view["link"]["source"], view["link"]["protocol"]) == ("live", "sim", 2)
    assert view["board"]["phase"] == "IDLE" and view["board"]["problem"] is None
    assert view["servos"]["known"] == "board" and view["servos"]["storable"]
    assert view["gains"]["x"] == view["gains"]["defaults"]


def test_without_a_board_everything_says_so(station):
    view = station.view()
    assert view["link"]["status"] == "closed" and view["board"]["phase"] is None
    assert view["can"]["arm"] == view["can"]["jog"] == "Connect the flight computer first."
    assert refused(station, "arm", confirm="ARM") == "Connect the flight computer first."
    assert refused(station, "nonsense") == "There is no such command."


def test_a_pulled_cable_is_lost_and_comes_back(connected, monkeypatch):
    monkeypatch.setattr(station_module, "AWAY", 0.6)
    connected.simulate({"unplug": True})
    wait(connected, lambda: connected.status == "lost")
    view = connected.view()
    assert "unplugged" in view["link"]["error"] or "pulled" in view["link"]["error"]
    assert view["can"]["jog"] == "The connection is lost. The station tries to get it back."
    assert view["can"]["chute_lock"] is None
    wait(connected, lambda: connected.live and connected.gains.board["y"])
    assert {"Connection lost", "The port is open again"} <= set(texts(connected, "link"))


def test_a_lost_armed_board_is_the_first_alert(connected, monkeypatch):
    monkeypatch.setattr(station_module, "AWAY", 30.0)
    ok(connected, "arm", confirm="ARM")
    connected.simulate({"unplug": True})
    wait(connected, lambda: connected.status == "lost")
    first = connected.view()["alerts"][0]
    assert first["tone"] == "danger" and first["title"] == "No contact with an armed board"


def test_connects_to_the_only_board_and_complains_once(station, monkeypatch):
    tried = []

    def busy(port, baud=115200):
        tried.append(port)
        raise TransportError(f"{port} is in use by another program")

    monkeypatch.setattr(station_module, "find_ports", lambda: [Port("COM5", "Teensy", True)])
    monkeypatch.setattr(station_module, "SerialTransport", busy)
    station.connect_by_itself = True
    wait(station, lambda: len(tried) >= 3, 6.0)
    assert station.view()["link"]["error"] == "COM5 is in use by another program"
    assert texts(station).count("There is a board, but it cannot be opened") == 1


def test_a_port_that_cannot_be_opened_leaves_the_connection(connected, monkeypatch):
    def busy(port, baud=115200):
        raise TransportError(f"{port} is in use by another program")

    monkeypatch.setattr(station_module, "SerialTransport", busy)
    with pytest.raises(TransportError, match="in use"):
        connected.connect_serial("COM5")
    assert connected.live and connected.source == "sim"


# --- servos ---------------------------------------------------------------------------------------------------------------


def test_nozzle_goes_where_it_is_sent_after_calibration(connected):
    sim = connected._sim
    for servo, name in ((1, "j6"), (2, "j7")):
        center, ratio, sign = sim.rocket.linkage[servo]
        ok(connected, "save_servo", servo=name, center=center, ratio=ratio, sign=int(sign), low=center - 6 * ratio, high=center + 6 * ratio)
    ok(connected, "jog", x=3, y=-2)
    time.sleep(0.3)
    assert sim.nozzle == pytest.approx((3, -2), abs=0.1)
    ok(connected, "center")
    time.sleep(0.3)
    assert sim.nozzle == pytest.approx((0, 0), abs=0.1)


def test_calibration_and_mount_outlive_the_power(connected):
    ok(connected, "save_servo", servo="j6", center=93.5, ratio=4.8, low=65, high=122)
    said = ok(connected, "save_mount", kind="polar", limit=5)
    assert "Calibrate the servos" in said
    servos = connected.view()["servos"]
    assert servos["mount"] == {"kind": "polar", "limit": 5, "turn": 400, "saved": True, "range": (-90, 90)}
    assert (servos["j7"]["ratio"], servos["j7"]["low"], servos["j7"]["high"]) == (4.5, 67, 113) and not servos["j7"]["saved"]
    connected.simulate({"restart": True})
    wait(connected, lambda: connected.board.restarts == 1 and connected.servos.known == "board")
    assert connected.servos.mount["kind"] == "polar"
    ok(connected, "save_mount", kind="xy", limit=5)       # each mount has numbers of its own
    j6 = connected.view()["servos"]["j6"]
    assert (j6["center"], j6["ratio"], j6["low"], j6["high"], j6["saved"], j6["calibrated"]) == (93.5, 4.8, 65, 122, True, True)


def test_numbers_that_every_board_starts_with_only_count_once_measured(connected):
    ok(connected, "save_mount", kind="polar", limit=5)
    ok(connected, "save_servo", servo="j6", low=5)
    assert connected.view()["servos"]["j6"]["saved"] and not connected.servos.calibrated("j6")
    ok(connected, "save_servo", servo="j6", center=90, ratio=1, low=0, high=180)
    assert connected.servos.calibrated("j6")
    ok(connected, "save_mount", kind="xy", limit=5)
    assert not connected.servos.calibrated("j6")


def test_servos_never_pass_their_limits(connected):
    ok(connected, "save_servo", servo="j6", low=80, high=100)
    assert refused(connected, "servo_hold", servo="j6", angle=100.5) == "The angle has to be between 80 and 100."
    ok(connected, "servo_hold", servo="j6", angle=100)
    ok(connected, "jog", x=5, y=0)      # 90 + 6 * 5 would be 120
    wait(connected, lambda: connected.servos.angles["j6"] == 100)
    assert refused(connected, "save_servo", servo="j6", low=80, high=85) == "The limits have to be at least 10° apart."
    assert "outside the limits" in refused(connected, "save_servo", servo="j6", center=79)


def test_a_limit_alone_does_not_count_as_a_calibration(connected):
    for servo in ("j6", "j7"):
        ok(connected, "save_servo", servo=servo, low=60, high=120)
    ok(connected, "save_servo", servo="chute", stowed=25, released=140)
    entry = check(connected, "calibration")
    assert entry["status"] == "fail" and entry["detail"].startswith("Not calibrated: J6, J7.")
    for servo in ("j6", "j7"):
        ok(connected, "save_servo", servo=servo, center=91)
    assert check(connected, "calibration")["status"] == "ok"


def test_parachute_servo_needs_its_word(connected):
    assert "locked" in refused(connected, "servo_hold", servo="chute", angle=40)
    assert refused(connected, "chute_unlock", confirm="deploy") == "Type DEPLOY to confirm."
    ok(connected, "chute_unlock", confirm="DEPLOY")
    ok(connected, "servo_hold", servo="chute", angle=40)
    wait(connected, lambda: connected.servos.chute_open)
    assert "Stow it first" in refused(connected, "arm", confirm="ARM")
    ok(connected, "chute_stow")
    wait(connected, lambda: not connected.servos.chute_open)
    ok(connected, "chute_lock")
    assert "locked" in refused(connected, "servo_hold", servo="chute", angle=40)
    assert refused(connected, "deploy_test") == "Type DEPLOY to confirm."


@pytest.mark.parametrize("kind", ["xy", "polar"])
def test_steering_check_points_the_nozzle_away_from_the_lean(connected, kind):
    connected.simulate({"mount": kind})
    if kind == "polar":
        ok(connected, "save_mount", kind="polar", limit=5)
    for servo, name in ((1, "j6"), (2, "j7")):
        center, ratio, sign = connected._sim.rocket.linkage[servo]
        low, high = (0, 180) if (kind, name) == ("polar", "j6") else (center - 6 * ratio, center + 6 * ratio)
        ok(connected, "save_servo", servo=name, center=center, ratio=ratio, sign=int(sign), low=low, high=high)
    connected.viewers = 1
    connected.simulate({"lean": [9, 0]})
    wait(connected, lambda: connected.board.lean and abs(connected.board.lean[0] - 9) < 0.5)
    ok(connected, "steering", on=True)
    time.sleep(0.6)
    x, y = connected._sim.nozzle
    assert (x, y) == pytest.approx((-3, 0), abs=0.35)      # to the limit at 15 deg
    ok(connected, "steering", on=False)
    wait(connected, lambda: not connected.servos.view()["steering"])


def test_released_firmware_keeps_limits_on_this_computer(station):
    connect(station, 1)
    assert not station.servos.storable and station.view()["servos"]["step"] == 1.0
    ok(station, "save_servo", servo="j6", low=80, high=100)
    assert "past its limits" in refused(station, "jog", x=3, y=0)
    ok(station, "jog", x=1, y=0)
    assert "cannot keep a calibration" in refused(station, "save_servo", servo="j6", center=92)
    assert "only knows the X/Y mount" in refused(station, "save_mount", kind="polar", limit=5)
    ok(station, "save_servo", servo="chute", low=0, high=100)       # its released angle, 150, is out of reach for tests now
    assert "past the limits" in refused(station, "deploy_test", confirm="DEPLOY")
    station.disconnect()
    connect(station, 1)
    assert (station.servos.cal["j6"]["low"], station.servos.cal["chute"]["high"]) == (80, 100)


# --- arming and flying ------------------------------------------------------------------------------------------------------


def test_arming_needs_its_word_and_locks_the_servos(connected):
    assert refused(connected, "arm") == refused(connected, "arm", confirm="arm") == "Type ARM to confirm."
    ok(connected, "arm", confirm="ARM")
    can = connected.view()["can"]
    assert can["arm"] == "The board is armed already." and can["disarm"] is None
    assert can["jog"] == "Servos can be moved only while the board is not armed. Disarm first."
    assert "before arming" in can["write_gains"] and "not armed" in can["run_tests"]
    assert ok(connected, "disarm") == "Disarmed"
    assert texts(connected, "phase")[-2:] == ["Armed", "Disarmed"] and "Arm" not in texts(connected, "command")


def test_a_whole_flight(connected):
    for servo, name in ((1, "j6"), (2, "j7")):
        center, ratio, sign = connected._sim.rocket.linkage[servo]
        ok(connected, "save_servo", servo=name, center=center, ratio=ratio, sign=int(sign), low=center - 6 * ratio, high=center + 6 * ratio)
    fly(connected)
    told = [text for text in texts(connected, "phase") if text != "Top of the flight"]       # that phase lasts one pass of the main loop, and telemetry may miss it
    assert told[-5:] == ["Armed", "Launch", "Motor burned out", "Parachute released", "Landed"]
    assert "stays in LANDED" in ok(connected, "disarm")
    assert "switched off and on" in connected.view()["can"]["arm"]
    view = connected.view()
    assert view["board"]["highest"] > 50 and not [alert for alert in view["alerts"] if alert["tone"] == "danger"]
    connected.simulate({"restart": True})
    wait(connected, lambda: connected.board.phase == "IDLE" and connected.board.sd_card)
    assert ok(connected, "sd_list") == "2 logs on the card"        # the simulated card has one of an earlier flight
    ok(connected, "sd_download", index=1)
    wait(connected, lambda: connected.sd.transfer is None)
    file = connected.view()["sd"]["files"][1]
    assert connected.sd.error is None and "_simulated" in file["flight"]
    connected.disconnect()
    log, recording = sorted(connected.library.list(), key=lambda info: info["kind"], reverse=True)
    assert log["simulated"] and recording["simulated"] and log["flew"] and recording["flew"]
    assert log["highest"] == pytest.approx(recording["highest"], abs=1.0)
    assert log["problems"] == [] and log["name"] == "Log of flight001"


def test_in_flight_the_board_cannot_be_disarmed_nor_moved(connected):
    ok(connected, "arm", confirm="ARM")
    time.sleep(0.3)
    connected.simulate({"launch": True})
    wait(connected, lambda: connected.board.phase in ("BOOST", "COAST"))
    assert "does not disarm" in refused(connected, "disarm")
    assert refused(connected, "jog", x=0, y=0) == "In flight the board alone moves the servos."


# --- errors, and why ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("fault, title", [("imu_fault", "The motion sensor does not answer"), ("baro_fault", "The barometer does not answer")])
def test_error_says_which_sensor_and_what_to_do(connected, fault, title):
    connected.simulate({fault: True, "restart": True})
    problem = wait(connected, lambda: connected.board.phase == "ERROR" and connected.problem and "Asking" not in connected.problem["detail"] and connected.problem)
    assert problem["title"] == title and "solder joints" in problem["detail"] and "switch the board off and on" in problem["detail"]
    view = connected.view()
    assert view["alerts"][0]["title"] == title and view["board"]["problem"] == problem
    assert title in check(connected, "sensors")["detail"]
    assert "cannot be armed" in view["can"]["arm"] and "moves nothing" in view["can"]["jog"]
    wait(connected, lambda: title in texts(connected, "alert"))
    assert view["sim"]["fault"] == {"imu_fault": "imu", "baro_fault": "baro"}[fault]
    assert "moves nothing" in refused(connected, "run_tests", ids=[8])
    ok(connected, "run_tests")
    assert 8 not in connected.tests.queue
    connected.simulate({fault: False, "restart": True})
    wait(connected, lambda: connected.board.phase == "IDLE")
    assert connected.view()["board"]["problem"] is None


def test_frozen_sensors_are_two_alerts(connected):
    connected.simulate({"frozen": True})
    wait(connected, lambda: {"The motion sensor is frozen", "The barometer is frozen"} <= {alert["title"] for alert in connected.view()["alerts"]}, 20)


def test_restart_is_told_once_and_gains_can_be_brought_back(connected):
    tuned = {"kp": 0.9, "ki": 0.05, "kd": 0.2}
    ok(connected, "write_gains", x=tuned, y=tuned)
    assert connected.view()["gains"]["forgotten"] is None
    ok(connected, "arm", confirm="ARM")
    connected.simulate({"restart": True})
    wait(connected, lambda: connected.board.restarts == 1 and connected.gains.board["y"])
    view = connected.view()
    assert view["gains"]["forgotten"] == {"x": tuned, "y": tuned}
    alert = next(alert for alert in view["alerts"] if alert["id"] == "restart")
    assert alert["tone"] == "danger" and alert["detail"] == "It was in ARMED before, and is no longer armed. It has forgotten the gains that were set."
    time.sleep(0.3)
    assert texts(connected).count("The board has started again") == 1
    ok(connected, "write_gains", x=view["gains"]["defaults"], y=view["gains"]["defaults"])
    assert connected.view()["gains"]["forgotten"] is None       # on purpose


def test_battery_and_card_are_checked(connected):
    connected.simulate({"battery": False, "card": False, "restart": True})
    wait(connected, lambda: connected.board.restarts == 1 and connected.board.battery and connected.board.battery["state"] == "none")
    assert check(connected, "battery")["value"] == "USB only"
    assert check(connected, "card")["value"] == "Missing"
    assert "no SD card" in refused(connected, "sd_list")


# --- self tests -------------------------------------------------------------------------------------------------------------------


def test_actuators_pass_only_when_somebody_has_seen_them(connected):
    ok(connected, "run_tests")
    wait(connected, lambda: connected.tests.running is None and not connected.tests.queue and len(connected.tests.results) == 11, 30)
    assert connected.tests.missing == ["Nozzle", "Buzzer", "Status light"] and connected.tests.failed == []     # there is no radio, and none is needed
    ok(connected, "test_seen", id=8, seen=True)
    ok(connected, "test_seen", id=9, seen=False)
    ok(connected, "test_seen", id=10, seen=True)
    assert connected.tests.missing == [] and connected.tests.failed == ["Buzzer"]
    assert check(connected, "tests")["status"] == "fail"
    assert refused(connected, "test_seen", id=0, seen=True) == "Run this test first."


# --- log and messages ----------------------------------------------------------------------------------------------------------------


def test_commands_stay_in_the_list_of_messages(connected):
    QuickSim.speed = 25.0
    ok(connected, "jog", x=1, y=0)
    time.sleep(1.0)
    end, rows = connected.frames_since(-1)
    assert [row["n"] for row in rows] == sorted(row["n"] for row in rows) and rows[-1]["n"] == end
    sent = next(row for row in rows if row["type"] == "CMD_GIMBAL_JOG")
    assert sent["direction"] == "out" and sent["text"] == "nozzle to 1.00° 0.00°"
    assert sum(row["type"].startswith("TELEM") for row in rows) == 400
    assert connected.frames_since(end - 3)[1][0]["n"] >= end - 2


def test_replay_of_a_recording(connected):
    ok(connected, "arm", confirm="ARM")
    time.sleep(0.6)
    ok(connected, "disarm")
    ok(connected, "arm", confirm="ARM")
    connected.simulate({"launch": True})
    wait(connected, lambda: connected.board.phase == "DESCENT", 30)
    connected.disconnect()
    flight = connected.library.list()[0]
    connected.connect_replay(flight["id"], 20)
    wait(connected, lambda: connected.status == "closed")
    view = connected.view()
    assert view["link"]["source"] == "replay" and view["link"]["flight"] == flight["id"] and view["board"]["phase"] == "DESCENT"
    assert view["link"]["progress"]["time"] == view["link"]["progress"]["duration"]
    assert view["can"]["arm"] == "This is a recording. There is no board to command."
    assert math.isfinite(view["board"]["altitude"])


def test_a_replay_has_not_ended_before_all_of_it_has_been_taken(connected, monkeypatch):
    """The computer may be busy for longer than the rest of the recording takes."""
    time.sleep(0.5)
    connected.recorder.flush()
    (connected.library.folder / "short.embr").write_bytes(connected.recorder.path.read_bytes())
    connected.disconnect()
    read = ReplayTransport.read
    monkeypatch.setattr(ReplayTransport, "read", lambda self: (time.sleep(0.3), read(self))[1])
    connected.connect_replay("short.embr", 20)
    wait(connected, lambda: connected.status == "closed")
    assert connected.board.heard is not None and connected.board.phase == "IDLE"


# --- overrides ----------------------------------------------------------------------------------------------------------


def on(station, id: str) -> bool:
    return bool((override := check(station, id)["override"]) and override["on"])


def test_a_battery_that_is_not_measured_is_not_the_same_as_none(connected):
    connected.simulate({"gauge_fault": True})
    wait(connected, lambda: connected.board.battery["state"] == "unmeasured")
    entry = check(connected, "battery")
    assert (entry["status"], entry["value"]) == ("warn", "Not measured") and "a battery is connected" in entry["detail"]
    assert connected.view()["servos"]["powered"] and check(connected, "rails")["status"] == "ok"
    ok(connected, "arm", confirm="ARM")
    assert not [alert for alert in connected.view()["alerts"] if alert["id"] == "battery"]


def test_an_override_takes_a_check_off_the_count_and_covers_only_that_problem(connected):
    connected.simulate({"gauge_fault": True})
    wait(connected, lambda: check(connected, "battery")["value"] == "Not measured")
    before = connected.view()["checks"]
    connected.checks.override(["battery"], True)
    now = connected.view()["checks"]
    assert (now["warn"], now["overridden"], on(connected, "battery")) == (before["warn"] - 1, 1, True)
    assert check(connected, "battery")["status"] == "warn"       # it is still said what is wrong
    connected.simulate({"battery": False})
    wait(connected, lambda: check(connected, "battery")["value"] == "USB only")
    assert not on(connected, "battery") and connected.view()["checks"]["overridden"] == 0
    connected.checks.override(["battery"], True)
    assert on(connected, "battery")
    connected.checks.override(["battery"], False)
    assert not on(connected, "battery")
    assert {"Overridden: Battery", "Override removed: Battery"} <= set(texts(connected, "app"))


def test_everything_that_is_not_in_order_can_be_overridden_and_is_noted_when_arming(connected):
    checks = connected.view()["checks"]
    open_ = [c["id"] for c in checks["auto"] if c["status"] in ("fail", "warn")] + [item["id"] for item in checks["manual"]]
    connected.checks.override(open_, True)
    checks = connected.view()["checks"]
    assert (checks["fail"], checks["warn"], checks["open"], checks["overridden"]) == (0, 0, 0, len(open_))
    connected.checks.tick_off(checks["manual"][0]["id"], True)
    assert not connected.view()["checks"]["manual"][0]["overridden"]
    ok(connected, "arm", confirm="ARM")
    assert f"Armed with {len(open_) - 1} checks overridden" in texts(connected, "app")
    ok(connected, "disarm")
    connect(connected)
    assert connected.view()["checks"]["overridden"] == 0         # each connection begins without


def test_a_lean_that_gets_worse_counts_again(connected):
    connected.simulate({"lean": [12, 0]})
    wait(connected, lambda: check(connected, "upright")["status"] == "fail" and connected.board.tilt > 11)
    connected.checks.override(["upright"], True)
    connected.simulate({"lean": [5, 0]})
    wait(connected, lambda: check(connected, "upright")["status"] == "warn")
    assert on(connected, "upright")
    connected.simulate({"lean": [40, 0]})
    wait(connected, lambda: connected.board.tilt > 35)
    assert not on(connected, "upright")


def test_a_sensor_that_is_silent_cannot_be_overridden(connected):
    connected.simulate({"baro_fault": True, "restart": True})
    wait(connected, lambda: connected.board.phase == "ERROR")
    with pytest.raises(Refused, match="the board itself refuses"):
        connected.checks.override(["sensors"], True)
    assert not on(connected, "sensors") and "an override does not help" in refused(connected, "arm", confirm="ARM")


def test_the_parachute_servo_keeps_from_arming_only_until_it_is_overridden(connected):
    ok(connected, "chute_unlock", confirm="DEPLOY")
    ok(connected, "servo_hold", servo="chute", angle=90)
    wait(connected, lambda: connected.servos.chute_open)
    assert "override that check" in refused(connected, "arm", confirm="ARM")
    connected.checks.override(["chute"], True)
    ok(connected, "arm", confirm="ARM")
    wait(connected, lambda: not connected.board.deployed)       # the firmware stows it


# --- over the radio -------------------------------------------------------------------------------------------------------


def test_the_ground_radio_is_told_from_a_flight_computer(monkeypatch):
    from types import SimpleNamespace

    from ember_gs.core import ports

    def port(device, vid, pid):
        return SimpleNamespace(device=device, vid=vid, pid=pid, description="")

    monkeypatch.setattr(ports.list_ports, "comports", lambda: [port("COM3", 0x239A, 0x8013), port("COM4", 0x239A, 0x0013), port("COM5", 0x16C0, 0x0483)])
    assert [(p.device, p.name, p.board, p.radio) for p in ports.find_ports()] == [
        ("COM5", "Teensy flight computer", True, False), ("COM3", "Ground radio", True, True), ("COM4", "Serial port", False, False)]


def test_a_lost_board_does_not_come_back_as_the_radio(station, monkeypatch):
    opened = []

    class Pulled(SimTransport):
        def __init__(self, port, baud=115200):
            opened.append(port)
            if len(opened) > 1:
                raise TransportError("gone")
            super().__init__(SimBoard())
            self.unplug()

    monkeypatch.setattr(station_module, "find_ports", lambda: [Port("COM7", "Ground radio", True, True)])
    monkeypatch.setattr(station_module, "SerialTransport", Pulled)
    station.connect_serial("COM5")
    wait(station, lambda: len(opened) >= 3)
    assert set(opened) == {"COM5"} and not station.radio


def test_a_drag_over_the_radio_sends_no_more_than_it_takes(connected):
    connected.radio = True
    sent = []
    connected.commander.tell = lambda msg, answer=None: sent.append(msg)
    for _ in range(20):
        connected.servos.jog_live(1, 1)
    assert len(sent) == 1
    connected.radio = False
    for _ in range(20):
        connected.servos.jog_live(1, 1)
    assert len(sent) == 21


def test_the_rate_over_the_radio_is_measured_by_what_was_asked(connected, monkeypatch):
    def link():
        return next(c for c in connected.view()["checks"]["auto"] if c["id"] == "link")

    connected.radio = True
    monkeypatch.setattr(type(connected), "connected_for", property(lambda self: 10.0))
    monkeypatch.setattr(type(connected), "rate", property(lambda self: 19.0))
    assert link()["status"] == "ok"
    ok(connected, "radio_rate", hz=50)
    assert link()["status"] == "warn" and "antennas" in link()["detail"]
