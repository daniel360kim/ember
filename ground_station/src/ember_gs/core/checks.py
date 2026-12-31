"""What to look at before a flight, worked out from telemetry, and the alerts that everybody has to see.

A check never stands in the way of arming; what does is in ``rules.py``. The operator decides, and the dialog that
asks for the word ARM lists what is not in order. A check that is not in order can be overridden: it no longer counts,
but stays in sight, and only for the problem that it had then. Whatever is worse, or something else, counts again.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import TYPE_CHECKING

from .board import FLYING
from .commander import Refused
from .files import read_json, write_json
from .part import Part

if TYPE_CHECKING:
    from .station import Station

UPRIGHT, LEANING = 3.0, 8.0         # deg from the vertical on the pad
LOOP_LATE = 5000                    # us; the control loop steps by at most this much, so what is longer is lost to the detectors

_WEIGHT = {"ok": 0, "unknown": 1, "busy": 1, "warn": 2, "fail": 3}
_GROWS = 5.0                        # deg or m; by so much a measured value may get worse before an override no longer covers it
_OPEN = (1, "not ticked", 0.0)      # an item of the own list
_BLIND = "This cannot be overridden: the board itself refuses to arm without both sensors. It could not steer or notice the top of the flight, so the parachute would stay in."

LIST = (        # what somebody has to look at who stands next to the rocket
    "Motor in, igniter not connected yet",
    "Parachute packed, line free, bay closed",
    "Nozzle moves freely and nothing touches the servo horns",
    "Battery fixed in place, plugs secured",
    "Launch rod or rail clean, rocket slides",
    "Wind and area checked, people at a distance",
)


class Checks(Part):
    """The operator's list is kept on this computer. Its ticks and all overrides belong to one connection."""

    def __init__(self, station: Station) -> None:
        super().__init__(station)
        self._file = station.folder / "checklist.json"
        self.items: list[str] = [str(item) for item in read_json(self._file, {"items": list(LIST)}).get("items", LIST)]
        self.done: set[str] = set()
        self._overridden: dict[str, tuple[int, str, float]] = {}        # what each override covers; also for items of the list

    def begin(self) -> None:
        """A new connection."""
        self.done.clear()
        self._overridden.clear()

    def write(self, items: list[str]) -> None:
        self.items = list(dict.fromkeys(text for item in items if (text := " ".join(str(item).split())[:200])))[:60]
        keys = {_key(item) for item in self.items}
        self.done &= keys
        self._overridden = {id: problem for id, problem in self._overridden.items() if id in keys or problem != _OPEN}
        write_json(self._file, {"items": self.items})

    def tick_off(self, item: str, done: bool) -> None:
        if item not in {_key(text) for text in self.items}:
            raise KeyError(item)
        (self.done.add if done else self.done.discard)(item)
        if done:
            self._overridden.pop(item, None)

    # --- overrides ----------------------------------------------------------------------------------------------------

    def override(self, ids: list[str], on: bool) -> None:
        """All of them or, with a reason, none. What has come in order meanwhile is left alone."""
        found = {check["id"]: check for check in automatic(self.station)}
        own = {_key(text): text for text in self.items}
        if unknown := [id for id in ids if id not in found and id not in own and id not in self._overridden]:
            raise KeyError(unknown[0])
        if on:
            for id in ids:
                if id in found and (override := found[id]["override"]) and override["refused"]:
                    raise Refused(f"{found[id]['title']}: {override['refused']}")
        changed: list[str] = []
        for id in dict.fromkeys(ids):
            if not on:
                if self._overridden.pop(id, None) is None:
                    continue
            elif id in own and id not in self.done:
                self._overridden[id] = _OPEN
            elif id in found and found[id]["override"] and not found[id]["override"]["on"]:
                self._overridden[id] = found[id]["problem"]
            else:
                continue
            changed.append(found[id]["title"] if id in found else own.get(id, id))
        if len(changed) == 1:
            detail = next((check["detail"] for check in found.values() if check["id"] in ids), "On your own list, not ticked.")
            self.station.log("app", *("warn", f"Overridden: {changed[0]}", detail) if on else ("neutral", f"Override removed: {changed[0]}"))
        elif changed:
            self.station.log("app", *("warn", f"{len(changed)} checks overridden") if on else ("neutral", f"{len(changed)} overrides removed"), ", ".join(changed))

    def overrides(self, id: str) -> bool:
        return id in self._overridden

    def covers(self, id: str, problem: tuple[int, str, float]) -> bool:
        """Whether an override stands for a check as it is now."""
        if (known := self._overridden.get(id)) is None:
            return False
        return problem[0] == 0 or (problem[0] <= known[0] and problem[1] == known[1] and problem[2] <= known[2] + _GROWS)

    def names(self) -> list[str]:
        """Of everything that is overridden."""
        view = self.view()
        return [check["title"] for check in view["auto"] if check["override"] and check["override"]["on"]] + [item["text"] for item in view["manual"] if item["overridden"]]

    def view(self) -> dict:
        auto = [{name: value for name, value in check.items() if name != "problem"} for check in automatic(self.station)]
        manual = [{"id": key, "text": text, "done": key in self.done, "overridden": key in self._overridden} for text in self.items if (key := _key(text))]
        counted = [check for check in auto if not (check["override"] and check["override"]["on"])]
        return {
            "auto": auto, "manual": manual, "fail": sum(check["status"] == "fail" for check in counted), "warn": sum(check["status"] == "warn" for check in counted),
            "open": sum(not item["done"] and not item["overridden"] for item in manual),
            "overridden": len(auto) - len(counted) + sum(item["overridden"] for item in manual),
        }


def _key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def automatic(station: Station) -> list[dict]:
    out: list[dict] = []

    def check(id: str, group: str, title: str, status: str, value: str | None = None, detail: str = "", action: dict | None = None, *,
              refused: str | None = None, about: str | None = None, size: float = 0.0, lasting: bool = False) -> None:
        """
        `refused`: why it cannot be overridden. `about`: what makes it another problem, when the detail has numbers in it. `size`: how bad
        it is, if that can be measured. `lasting`: busy, and maybe for long.
        """
        problem = (_WEIGHT[status], f"{title}: {detail if about is None else about}", size)
        on = station.checks.covers(id, problem)
        out.append({"id": id, "group": group, "title": title, "status": status, "value": value, "detail": detail, "action": action, "problem": problem,
                    "override": {"on": on, "refused": refused} if on or lasting or status in ("fail", "warn") else None})

    board, status = station.board, station.board.status
    if board.heard is None or station.status in ("closed", "lost", "waiting"):
        check("link", "Connection", "Flight computer", "unknown", None, "Connect the flight computer.")
        return out
    before_flight = board.phase in ("IDLE", "ARMED", "ERROR")

    # --- connection
    if not station.live:
        check("link", "Connection", "Flight computer", "fail", f"{station.age:.0f} s", "Nothing has arrived for a while. " + ("Is the rocket switched on and in range?" if station.radio else "Check the cable."),
              refused="This cannot be overridden: no command reaches the board now.")
    elif station.radio and station.rate < 0.6 * station.radio_hz and station.connected_for > 4:
        check("link", "Connection", "Flight computer", "warn", f"{station.rate:.0f} per s", f"The board sends {station.radio_hz} a second over the radio and many are lost. Bring the antennas closer or turn them.")
    elif not station.radio and station.rate < 40 and station.connected_for > 4:
        check("link", "Connection", "Flight computer", "warn", f"{station.rate:.0f} per s", "Fewer messages arrive than the board sends over USB. Try another cable or port.")
    else:
        check("link", "Connection", "Flight computer", "ok", f"{station.rate:.0f} per s", "Messages arrive as fast as the board sends them.")
    if board.restarts:
        check("restarts", "Connection", "Restarts", "warn", str(board.restarts), "The board has started again since you connected. If nobody switched it off, look for a loose plug or a weak battery.",
              size=_GROWS * 2 * board.restarts)      # each further one counts

    # --- power
    battery = board.battery
    if status is None:
        check("battery", "Power", "Battery", "busy", None, "Waiting for the first reading.")
    else:
        volts = f"{battery['volts']:.2f} V"
        match battery["state"]:
            case "none":
                check("battery", "Power", "Battery", "fail", "USB only", "Connect the battery. Without it the servos do not move, so neither steering nor parachute work.")
            case "unmeasured":
                check("battery", "Power", "Battery", "warn", "Not measured", "The servos have their 6 V, so a battery is connected, but the board reads no voltage from it and will not notice when it runs low. "
                      "Measure it with a meter before the flight. The fault is on the board, between the battery and the pin that measures it.")
            case "empty":
                check("battery", "Power", "Battery", "fail", volts, "Empty. Charge it before the flight.")
            case "low":
                check("battery", "Power", "Battery", "warn", volts, "Below 7.3 V. It may not last while the servos work; charge it.")
            case _:
                check("battery", "Power", "Battery", "ok", volts, "Enough for a flight.")
        rails = [("6 V servos", status.v6_mV / 1000, 5.7, 6.3), ("5 V", status.v5_mV / 1000, 4.75, 5.25), ("3.3 V", status.v3_mV / 1000, 3.15, 3.45)]
        wrong = [f"{name}: {volts:.2f} V" for name, volts, low, high in rails if not low <= volts <= high and not (name[0] == "6" and battery["state"] == "none")]
        check("rails", "Power", "Supply voltages", "fail" if wrong else "ok", " · ".join(f"{volts:.2f}" for _, volts, *_ in rails) + " V",
              f"Outside their limits: {', '.join(wrong)}." if wrong else "6 V needs the battery; 5 V and 3.3 V are right." if battery["state"] == "none" else "All three are right.",
              about=" ".join(text.split(":")[0] for text in wrong))

    # --- sensors
    if problem := station.problem:
        check("sensors", "Sensors", "Sensors", "fail", None, f"{problem['title']}. {problem['detail']}", {"label": "Test the sensors", "command": "run_tests", "args": {"ids": [0, 1]}},
              refused=_BLIND)
    elif board.sensor_error:
        check("sensors", "Sensors", "Sensors", "fail", None, "One of the sensors did not answer when the board started.", refused=_BLIND)
    elif board.frozen_imu:
        check("sensors", "Sensors", "Motion sensor", "fail", "Frozen", "It repeats the same values. Switch the board off and on.")
    elif board.frozen_baro:
        check("sensors", "Sensors", "Barometer", "fail", "Frozen", "It repeats the same values. Switch the board off and on.")
    else:
        check("sensors", "Sensors", "Sensors", "ok", None, "Motion sensor and barometer deliver.")
    if before_flight and not board.sensor_error and board.accel is not None:
        pull = math.hypot(*board.accel)
        if not board.still:
            check("still", "Sensors", "Standing still", "busy", "Moving", "The gyro settles during two seconds without movement. Leave the rocket alone.", lasting=True)
        elif not 0.95 <= pull <= 1.05:
            check("still", "Sensors", "Gravity", "warn", f"{pull:.2f} g", "At rest this should be 1.00 g. The motion sensor may be off.")
        else:
            check("still", "Sensors", "Standing still", "ok", f"{pull:.2f} g", "The gyro has settled.")
        tilt = board.tilt
        check("upright", "Sensors", "Upright", "ok" if tilt <= UPRIGHT else "warn" if tilt <= LEANING else "fail", f"{tilt:.1f}°",
              "The rocket will steer to the vertical." if tilt <= UPRIGHT else "The rocket leans. It will steer to the vertical as soon as it leaves the rail.", size=tilt)
        off = abs(board.altitude)
        check("altitude", "Sensors", "Altitude", "ok" if off <= 1.5 else "warn", f"{board.altitude:+.1f} m",
              "Zero is here." if off <= 1.5 else "Set zero again on the pad: the pressure of the air has changed.", {"label": "Set zero here", "command": "zero"}, size=off)

    # --- storage
    if not board.sd_card:
        check("card", "Storage", "SD card", "fail", "Missing", "The board found no card when it started, so it would keep no log. Put one in, then switch the board off and on.")
    elif board.phase in ("ARMED", "BOOST", "COAST", "DESCENT") and status is not None and status.log_state != 1 and station.since_armed > 2.5:
        check("card", "Storage", "SD card", "fail", "Not logging", "The board is armed but writes no log. Disarm, and check the card.")
    else:
        check("card", "Storage", "SD card", "ok", "Logging" if status is not None and status.log_state == 1 else "Ready", "The log starts with arming.")
    if station.recorder and station.recorder.error:
        check("recording", "Storage", "Recording on this computer", "fail", None, station.recorder.error)

    # --- steering
    servos = station.servos
    polar = servos.mount["kind"] == "polar"
    if servos.known == "unknown":
        check("mount", "Steering", "Nozzle mount", "busy", None, "Reading it from the board.")
    else:
        mount = "Polar" if polar else "X/Y"
        if servos.storable and not servos.mount["saved"]:
            check("mount", "Steering", "Nozzle mount", "warn", mount, "This is what the firmware assumes; nobody has told the board which mount it steers. Choose it once under Servos.", {"label": "Open Servos", "page": "servos"})
        else:
            check("mount", "Steering", "Nozzle mount", "ok", mount, "The rotation servo has to turn before the nozzle pushes the right way, so this mount steers later than an X/Y one. Fly it in Ember Studio first." if polar else "J6 moves the nozzle in x, J7 in y.")
        missing = [name for name, title in (("j6", "J6"), ("j7", "J7"), ("chute", "parachute")) if not servos.calibrated(name)]
        if not servos.storable:
            check("calibration", "Steering", "Servo calibration", "warn", "Cannot tell", "This firmware has the calibration in its source. Newer firmware keeps it on the board.", {"label": "Open Servos", "page": "servos"})
        elif missing:
            names = {"j6": "J6", "j7": "J7", "chute": "the parachute servo"}
            check("calibration", "Steering", "Servo calibration", "fail" if "chute" not in missing or len(missing) > 1 else "warn", f"{len(missing)} missing",
                  f"Not calibrated: {', '.join(names[name] for name in missing)}. The nozzle would not point where the controller wants it.", {"label": "Calibrate", "page": "servos"})
        else:
            check("calibration", "Steering", "Servo calibration", "ok", "Saved", "The board keeps it.")
    if before_flight and board.gimbal is not None:
        held = any(servos.view()["held"][name] for name in ("j6", "j7"))
        off = math.hypot(*board.gimbal)
        if held or off > 0.1:
            check("nozzle", "Steering", "Nozzle", "warn", "Held" if held else f"{off:.1f}°", "Not centered. Arming centers it.", {"label": "Center", "command": "center"})
        else:
            check("nozzle", "Steering", "Nozzle", "ok", "Centered", "Straight, as far as the calibration is right.")
    gains = station.gains
    if gains.board["x"] is None or gains.board["y"] is None:
        check("gains", "Steering", "Controller gains", "busy", None, "Reading them from the board.")
    else:
        same = gains.board["x"] == gains.board["y"]
        default = all(gains.board[axis] == gains.view()["defaults"] for axis in "xy")
        text = " · ".join(f"{gains.board['x'][name]:g}" for name in ("kp", "ki", "kd")) if same else "X and Y differ"
        check("gains", "Steering", "Controller gains", "warn" if default else "ok", text,
              "These are what the firmware starts with, not tuned for your rocket." if default else "Set since the board was switched on. It forgets them when it is switched off.", {"label": "Open Gains", "page": "gains"})

    # --- parachute
    if servos.chute_open and not board.flying and board.phase != "LANDED":
        check("chute", "Recovery", "Parachute servo", "fail", "Not stowed", "It does not stand where it holds the parachute.", {"label": "Stow", "command": "chute_stow"})
    elif board.deployed:
        check("chute", "Recovery", "Parachute servo", "ok", "Released")
    else:
        check("chute", "Recovery", "Parachute servo", "ok", "Stowed", "Stands where it holds the parachute.")

    # --- the board itself
    if status is not None and board.phase != "LANDED" and not station.sd.busy_lately:
        late = status.loop_us_max > LOOP_LATE
        check("loop", "Flight computer", "Main loop", "warn" if late else "ok", f"{status.loop_us_max / 1000:.1f} ms",
              "It was held up for longer than the detectors of launch and apogee can make up for. A slow SD card does that." if late else "Longest pass of the last second. The controller runs a thousand times a second.")
    tests = station.tests
    if board.phase in ("IDLE", "ERROR"):
        if tests.running is not None:
            check("tests", "Flight computer", "Self tests", "busy", None, "Running.")
        elif tests.failed:
            check("tests", "Flight computer", "Self tests", "fail", f"{len(tests.failed)} failed", f"Not in order: {', '.join(tests.failed)}.", {"label": "Look", "page": "preflight"})
        elif tests.missing:
            check("tests", "Flight computer", "Self tests", "warn", f"{len(tests.missing)} to go", "Not all have run since the board was switched on, or nobody has said yet whether the nozzle, the buzzer and the light did what they should.", {"label": "Look", "page": "preflight"})
        else:
            check("tests", "Flight computer", "Self tests", "ok", "Passed", "All that matter have passed since the board was switched on.")
    return out


def alerts(station: Station) -> list[dict]:
    """The most urgent first. Few, short, and only what somebody has to do something about."""
    out: list[tuple[int, dict]] = []

    def alert(id: str, tone: str, title: str, detail: str, urgency: int = 5) -> None:
        out.append((urgency if tone == "danger" else urgency + 10, {"id": id, "tone": tone, "title": title, "detail": detail}))

    board = station.board
    if station.recorder is not None and station.recorder.error:
        alert("recording", "danger", "This flight is not being recorded", station.recorder.error, 4)
    if station.source in (None, "replay") or board.heard is None:
        if station.foreign:
            alert("version", "danger", f"The board speaks protocol {station.foreign}", "This ground station knows 1 and 2. Use the ground station that belongs to the firmware.", 1)
        return [entry for _, entry in sorted(out, key=lambda pair: pair[0])]

    if not station.live and board.armed:
        alert("lost", "danger", "No contact with an armed board", "Treat the rocket as live. It goes on without the ground station; to disarm it by hand, disconnect the battery.", 0)
    if station.live:
        if problem := station.problem:
            alert("error", "danger", problem["title"], problem["detail"], 1)
        elif board.sensor_error:
            alert("error", "danger", "A sensor failed when the board started", "The board refuses to be armed until it has been switched off and on with both sensors working.", 1)
        for id, frozen, title in (("frozen_imu", board.frozen_imu, "The motion sensor is frozen"), ("frozen_baro", board.frozen_baro, "The barometer is frozen")):
            if frozen and not board.sensor_error:
                alert(id, "danger", title, "It repeats the same values." + (" Do not launch: disarm." if board.phase == "ARMED" else " Switch the board off and on."), 1)
        battery = board.battery
        if battery is not None and battery["state"] in ("low", "empty"):
            empty = battery["state"] == "empty"
            alert("battery", "danger" if empty or board.armed else "warn", f"Battery {'empty' if empty else 'low'}, {battery['volts']:.1f} V", "Charge it before the flight." if not board.flying else "The servos may give way.", 3)
        if battery is not None and battery["state"] == "none" and board.phase == "ARMED":
            alert("battery", "danger", "Armed without a battery", "On USB alone the servos do not move: neither steering nor parachute would work. Disarm.", 1)
        status = board.status
        if board.phase in ("ARMED", "BOOST", "COAST") and station.since_armed > 2.5 and status is not None and status.log_state != 1:
            alert("log", "danger" if board.phase == "ARMED" else "warn", "The board writes no log", "Check the SD card. Without it only this recording is left of the flight.", 2)
        if station.servos.chute_open and board.phase in ("IDLE", "ARMED"):
            alert("chute", "danger" if board.phase == "ARMED" else "warn", "The parachute servo is not stowed", "It does not stand where it holds the parachute. Stow it before you pack." if board.phase == "IDLE" else "Disarm and stow it.", 2)
        if board.restarts and station.since_restart is not None and station.since_restart < 60:
            armed = station.restarted_in in ("ARMED", *FLYING)
            alert("restart", "danger" if armed else "warn", "The board has started again", " ".join(filter(None, (
                f"It was in {station.restarted_in} before{', and is no longer armed' if armed else ''}." if station.restarted_in else None,
                "It has forgotten the gains that were set." if station.gains.forgotten else None))), 2)
        if station.foreign:
            alert("version", "warn", "Some messages are in another version of the protocol", f"Version {station.foreign}. They are left out.", 8)
    return [entry for _, entry in sorted(out, key=lambda pair: pair[0])]
