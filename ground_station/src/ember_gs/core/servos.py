"""Servos: exact angles, what the nozzle hangs in, the calibration and its limits, and the steering check.

Servos go by their connectors, because what J6 and J7 do depends on the mount. The calibration is
``servo angle = center + sign * ratio * angle of the mount``.
"""

from __future__ import annotations

import math
import threading
import time

from ember_proto import messages as m

from .commander import Refused, reason
from .files import read_json, write_json
from .part import Part, confirmed, number

NUMBER = {"chute": m.SERVO_DEPLOY, "j6": m.SERVO_J6, "j7": m.SERVO_J7}
KINDS = ("xy", "polar")
TITLES = {"xy": {"j6": "Nozzle X (J6)", "j7": "Nozzle Y (J7)"}, "polar": {"j6": "Rotation (J6)", "j7": "Tilt (J7)"}}

UNLOCKED = 600.0            # s for which the parachute servo may be moved after DEPLOY has been typed
CHUTE_TOLERANCE = 0.6       # deg around the stowed angle that still count as stowed
SMALLEST_RANGE = 10.0       # deg between two limits, and between stowed and released

#: The steering check: the nozzle goes to its limit when the rocket leans this far.
FULL_LEAN = 15.0            # deg
STEERING_RATE = 25.0        # commands per second
RADIO_JOG = 0.1             # s between two commands of a drag or the steering check over the radio, which takes about 20 a second

# What firmware without a memory for it has built in: gimbal_math.h and pins.h.
_NOZZLE = {"center": 90.0, "ratio": 6.0, "sign": 1, "low": 60.0, "high": 120.0, "saved": False}
_CHUTE = {"stowed": 30.0, "released": 150.0, "low": 0.0, "high": 180.0, "saved": False}
_MOUNT = {"kind": "xy", "limit": 5.0, "turn": 400.0, "saved": False}

#: The ratios that the firmware assumes for servos that nobody has calibrated: servos.h.
_ASSUMED = {"xy": {"j6": 6.0, "j7": 6.0}, "polar": {"j6": 1.0, "j7": 4.5}}


class Servos(Part):
    def __init__(self, station) -> None:
        super().__init__(station)
        self._file = station.folder / "servo_limits.json"      # only for firmware that cannot keep them
        self._measured_file = station.folder / "servo_measured.json"
        self._measured: dict[str, list[float]] = read_json(self._measured_file, {})      # by mount and servo: center and ratio
        self._steering: threading.Event | None = None
        self.unlocked_until = 0.0
        self.forget()

    @property
    def commands(self):
        return {
            "jog": self.jog, "center": self.center, "servo_hold": self.hold, "chute_unlock": self.unlock, "chute_lock": self.lock, "chute_stow": self.stow,
            "deploy_test": self.deploy_test, "save_servo": self.save, "save_mount": self.save_mount, "read_servos": self.read, "steering": self.steer,
        }

    def forget(self) -> None:
        self._stop_steering()
        self.lock()
        self.known = "unknown"
        self.mount = dict(_MOUNT)
        self.cal = {"j6": dict(_NOZZLE), "j7": dict(_NOZZLE), "chute": dict(_CHUTE)}
        self.held: dict[str, float | None] = dict.fromkeys(NUMBER)       # deg, asked for directly
        self.angles: dict[str, float] | None = None     # as the board says it
        self._board_held = 0
        self._deploy_test_until = 0.0
        self._jogged = -math.inf

    # --- what the board says ---------------------------------------------------------------------------------------

    @property
    def storable(self) -> bool:
        return (self.station.board.protocol or 1) >= 2

    def meet(self) -> None:
        self.read()

    def read(self) -> str:
        if not self.storable:
            with self.station.changed:
                for servo, (low, high) in read_json(self._file, {}).items():
                    if servo in self.cal:
                        self.cal[servo] |= {"low": low, "high": high}
                self.known = "assumed"
            return "This firmware cannot be asked. These are the numbers it is built with, unless somebody changed them."
        self.do(m.CmdMountGet())
        for servo in NUMBER.values():
            self.do(m.CmdCalGet(servo))
        with self.station.changed:
            self.known = "board"
        return "Read from the board"

    def heard(self, message: object) -> None:
        if isinstance(message, m.CalData) and message.servo <= 2:
            servo = next(name for name, k in NUMBER.items() if k == message.servo)
            common = {"low": message.low_cdeg / 100, "high": message.high_cdeg / 100, "saved": bool(message.flags & m.STORED)}
            if servo == "chute":
                self.cal[servo] = {"stowed": _short(message.a), "released": _short(message.b), **common}
            else:
                self.cal[servo] = {"center": _short(message.a), "ratio": _short(message.b), "sign": -1 if message.c < 0 else 1, **common}
        elif isinstance(message, m.MountData) and message.kind < len(KINDS):
            self.mount = {"kind": KINDS[message.kind], "limit": _short(message.limit_deg), "turn": _short(message.turn_dps), "saved": bool(message.flags & m.STORED)}
        elif isinstance(message, m.TelemServo):
            self.angles = {name: message.angle_cdeg[k] / 100 for name, k in NUMBER.items()}
            self._board_held = message.held

    def armed(self) -> None:
        """Arming centers the nozzle and ends every test."""
        self._stop_steering()
        self.lock()
        self.held = {"j6": None, "j7": None, "chute": self.held["chute"] if not self.storable else None}

    # --- the nozzle -------------------------------------------------------------------------------------------------

    def jog(self, x: float, y: float) -> str:
        """The nozzle to an angle, by the calibration."""
        self._stop_steering()
        self.do(self._jog(x, y))
        return f"Nozzle at {x:g}°, {y:g}°"

    def jog_live(self, x: float, y: float) -> None:
        """While somebody drags. The next one follows at once, so nobody waits for the answer."""
        self._stop_steering()
        if self.station.radio and time.monotonic() - self._jogged < RADIO_JOG:
            return      # a command travels with each telemetry packet, and more would only queue up
        self.station.commander.tell(self._jog(x, y))
        self._jogged = time.monotonic()

    def _jog(self, x: float, y: float) -> m.CmdGimbalJog:
        limit = self.mount["limit"]
        x, y = number(x, "x", -limit, limit), number(y, "y", -limit, limit)
        if not self.storable:
            # Limits that only this computer knows are kept by this computer.
            for servo, value in (("j6", x), ("j7", y)):
                angle, cal = _forward(value, self.cal[servo]), self.cal[servo]
                if not cal["low"] - 0.01 <= angle <= cal["high"] + 0.01:
                    raise Refused(f"That would take {TITLES['xy'][servo]} to {angle:.1f}°, past its limits of {cal['low']:g}° to {cal['high']:g}°.")
        with self.station.changed:
            self.held["j6"] = self.held["j7"] = None
        return m.CmdGimbalJog(round(100 * x), round(100 * y))

    def center(self) -> str:
        self.jog(0.0, 0.0)
        return "Nozzle centered"

    # --- one servo ----------------------------------------------------------------------------------------------------

    def hold(self, servo: str, angle: float) -> str:
        """One servo to an angle of its own, past the calibration."""
        if servo not in NUMBER:
            raise Refused("There is no such servo.")
        self._stop_steering()
        if servo == "chute":
            self._need_unlocked()
        message, angle = self._hold(servo, angle)
        self.do(message)
        with self.station.changed:
            self.held[servo] = angle
        return f"{'Parachute servo' if servo == 'chute' else TITLES[self.mount['kind']][servo]} at {angle:g}°"

    def _hold(self, servo: str, angle: float) -> tuple[object, float]:
        cal = self.cal[servo]
        angle = number(angle, "the angle", cal["low"], cal["high"])
        if self.storable:
            return m.CmdServoRaw(NUMBER[servo], round(100 * angle)), round(angle, 2)
        # The released firmware only knows nozzle angles, and cuts the servo angle that follows to whole degrees.
        angle = round(angle)
        if servo == "chute":
            return m.CmdServoTest(m.SERVO_DEPLOY, 100 * angle), float(angle)
        if not 60 <= angle <= 120:
            raise Refused("This firmware moves the nozzle servos only between 60° and 120°.")
        deflection = math.ceil((angle - 90 + 0.01) / 0.06)      # hundredths of a degree, a little more than needed, so that nothing is lost in the cut
        return m.CmdServoTest(NUMBER[servo], max(-500, min(500, deflection))), float(angle)

    # --- the parachute ------------------------------------------------------------------------------------------------

    def unlock(self, confirm: str | None = None) -> str:
        confirmed(confirm, "DEPLOY")
        self.unlocked_until = time.monotonic() + UNLOCKED
        return "The parachute servo can be moved for ten minutes"

    def lock(self) -> str:
        self.unlocked_until = 0.0
        return "Locked"

    def _need_unlocked(self) -> None:
        if time.monotonic() > self.unlocked_until:
            raise Refused("The parachute servo is locked, because moving it can let the parachute go. Unlock it first.")

    @property
    def chute_open(self) -> bool:
        """The released firmware clears its flag after every servo test, so for that one the station has to remember."""
        if self.station.board.deployed:
            return True
        held = self.held["chute"]
        return not self.storable and held is not None and abs(held - self.cal["chute"]["stowed"]) > CHUTE_TOLERANCE

    def stow(self) -> str:
        """To the angle that holds the parachute. That is always the safe way, so it needs no word."""
        angle = self.cal["chute"]["stowed"]
        self.do(m.CmdServoTest(m.SERVO_DEPLOY, round(100 * angle)))
        with self.station.changed:
            self.held["chute"] = None
        return f"Stowed at {angle:g}°"

    def deploy_test(self, confirm: str | None = None) -> str:
        confirmed(confirm, "DEPLOY")
        cal = self.cal["chute"]
        if not cal["low"] <= cal["released"] <= cal["high"]:
            raise Refused(f"It would go to {cal['released']:g}°, past the limits of {cal['low']:g}° to {cal['high']:g}° that you have set.")
        with self.station.changed:
            self.held["chute"] = None
        self.do(m.CmdDeployTest(), tries=1, timeout=1.0)
        self._deploy_test_until = time.monotonic() + 3.2
        return "Released. The servo goes back after three seconds."

    # --- calibration --------------------------------------------------------------------------------------------------

    def save(self, servo: str, **changes) -> str:
        """Numbers that are left out stay as they are."""
        if servo not in NUMBER:
            raise Refused("There is no such servo.")
        unknown = set(changes) - (set(self.cal[servo]) - {"saved"})
        if unknown or not changes:
            raise Refused(f"There is nothing to save as {', '.join(sorted(unknown))}." if unknown else "There is nothing to save.")
        wanted = self._valid(servo, self.cal[servo] | changes)
        if not self.storable:
            if set(changes) - {"low", "high"}:
                raise Refused("The firmware on this board cannot keep a calibration. Put the numbers into its source, or flash the newest firmware.")
            with self.station.changed:
                self.cal[servo] |= wanted
            limits = read_json(self._file, {}) | {servo: [wanted["low"], wanted["high"]]}
            write_json(self._file, limits)
            return "Kept on this computer. They hold for tests from here, not in flight."
        first = (wanted["stowed"], wanted["released"], 0.0) if servo == "chute" else (wanted["center"], wanted["ratio"], float(wanted["sign"]))
        status = self.station.commander.ask(m.CmdCalSet(NUMBER[servo], *first, round(100 * wanted["low"]), round(100 * wanted["high"])), timeout=1.5)
        if status not in (m.AckStatus.OK, m.AckStatus.STORAGE_FAILED):
            raise Refused(reason(status, phase=self.station.board.phase))
        self.do(m.CmdCalGet(NUMBER[servo]))     # what counts is what the board has now
        if status is m.AckStatus.STORAGE_FAILED:
            raise Refused(reason(status))
        got = self.cal[servo]
        if not got["saved"] or any(abs(got[name] - wanted[name]) > 0.011 for name in wanted if name != "saved"):
            raise Refused("The board has other numbers now than the ones that were sent. Read them and try again.")
        if {"center", "ratio"} <= set(changes):
            self._measured[self._place(servo)] = [got["center"], got["ratio"]]
            write_json(self._measured_file, self._measured)
        return "Saved on the board. It keeps them when it is switched off."

    def _place(self, servo: str) -> str:
        return f"{self.mount['kind']}.{servo}"

    def calibrated(self, servo: str) -> bool:
        """
        Whether somebody has measured these numbers. The board only knows that it keeps them, which it also does when nothing but a limit has been
        changed. So the numbers that every board starts with only count when they were saved as measured from this computer.
        """
        cal = self.cal[servo]
        if servo == "chute" or not cal["saved"]:
            return cal["saved"]
        assumed = cal["center"] == 90 and cal["sign"] == 1 and abs(cal["ratio"] - _ASSUMED[self.mount["kind"]][servo]) < 1e-3
        return not assumed or self._measured.get(self._place(servo)) == [cal["center"], cal["ratio"]]

    def _valid(self, servo: str, cal: dict) -> dict:
        """The rules of the firmware, with reasons."""
        low, high = number(cal["low"], "the lower limit", 0, 180), number(cal["high"], "the upper limit", 0, 180)
        if high - low < SMALLEST_RANGE:
            raise Refused(f"The limits have to be at least {SMALLEST_RANGE:g}° apart.")
        limits = {"low": round(low, 2), "high": round(high, 2)}
        if servo == "chute":
            angles = {name: round(number(cal[name], f"the {name} angle", 0, 180), 2) for name in ("stowed", "released")}
            for name, angle in angles.items():
                # Limits that only this computer knows are for tests, and may keep the servo away from the angle that releases.
                if not low <= angle <= high and (self.storable or name == "stowed"):
                    raise Refused(f"The {name} angle, {angle:g}°, is outside the limits of {low:g}° to {high:g}°.")
            if abs(angles["stowed"] - angles["released"]) < SMALLEST_RANGE:
                raise Refused(f"Stowed and released have to be at least {SMALLEST_RANGE:g}° apart.")
            return angles | limits
        center = number(cal["center"], "the center", 0, 180)
        if not low <= center <= high:
            raise Refused(f"The center, {center:g}°, is outside the limits of {low:g}° to {high:g}°.")
        if cal["sign"] not in (1, -1):
            raise Refused("The direction has to be 1 or -1.")
        return {"center": round(center, 2), "ratio": round(number(cal["ratio"], "the ratio", 0.2, 12), 4), "sign": int(cal["sign"]), **limits}

    def save_mount(self, kind: str, limit: float, turn: float | None = None) -> str:
        if not self.storable:
            raise Refused("The firmware on this board only knows the X/Y mount. Flash the newest firmware to use another one.")
        if kind not in KINDS:
            raise Refused("There is no such mount.")
        self._stop_steering()
        turn = self.mount["turn"] if turn is None else turn
        message = m.CmdMountSet(KINDS.index(kind), number(limit, "the limit", 1, 15), number(turn, "the turning speed", 30, 2000))
        status = self.station.commander.ask(message, timeout=1.5)
        if status not in (m.AckStatus.OK, m.AckStatus.STORAGE_FAILED):
            raise Refused(reason(status, phase=self.station.board.phase))
        with self.station.changed:
            self.held["j6"] = self.held["j7"] = None
        self.read()     # each mount has a calibration of its own
        if status is m.AckStatus.STORAGE_FAILED:
            raise Refused(reason(status))
        return "Saved on the board. Calibrate the servos for this mount next." if not (self.calibrated("j6") and self.calibrated("j7")) else "Saved on the board"

    # --- steering check -----------------------------------------------------------------------------------------------

    def steer(self, on: bool, j6: dict | None = None, j7: dict | None = None) -> str:
        """The nozzle follows the lean of the rocket as it will in flight, so that somebody can see whether it does so to the right side."""
        self._stop_steering()
        if not on:
            self.center()
            return "Off, nozzle centered"
        draft = None
        if not self.storable:
            draft = {servo: self._valid(servo, self.cal[servo] | (cal or {})) for servo, cal in (("j6", j6), ("j7", j7))}
        stop = threading.Event()
        with self.station.changed:
            self._steering = stop
        threading.Thread(target=self._follow, args=(stop, draft), name="steering check", daemon=True).start()
        return "The nozzle follows the lean"

    def _follow(self, stop: threading.Event, draft: dict | None) -> None:
        station, board = self.station, self.station.board
        alone = 0.0
        try:
            pace = RADIO_JOG if station.radio else 1 / STEERING_RATE
            while not stop.wait(pace):
                with station.changed:
                    alone = 0.0 if station.viewers else alone + pace
                    if stop.is_set() or station.board is not board or board.phase != "IDLE" or not station.live or alone > 2.0:
                        break
                    for message in self._steering_commands(board.lean, draft):
                        station.commander.tell(message)
        except Refused:
            pass        # the connection has gone
        finally:
            with station.changed:
                if self._steering is stop:
                    self._steering = None
                    if station.board is board and board.phase == "IDLE" and station.live:
                        try:
                            station.commander.tell(m.CmdGimbalJog(0, 0))
                        except Refused:
                            pass

    def _steering_commands(self, lean: tuple[float, float], draft: dict | None) -> list[object]:
        """The end of the nozzle away from the side that the nose leans to."""
        limit = self.mount["limit"]
        x, y = (max(-limit, min(limit, v * limit / FULL_LEAN)) for v in (-lean[0], lean[1]))
        if draft is None:
            self.held["j6"] = self.held["j7"] = None
            return [m.CmdGimbalJog(round(100 * x), round(100 * y))]
        commands = []
        for servo, value in (("j6", x), ("j7", y)):
            cal = draft[servo]
            message, self.held[servo] = self._hold(servo, max(cal["low"], min(cal["high"], _forward(value, cal))))
            commands.append(message)
        return commands

    def _stop_steering(self) -> None:
        if (stop := self._steering) is not None:
            stop.set()
            self._steering = None

    # --- view -----------------------------------------------------------------------------------------------------------

    @property
    def reach(self) -> tuple[float, float] | None:
        """Directions that the rotation servo of a polar mount gets to."""
        if self.mount["kind"] != "polar":
            return None
        cal = self.cal["j6"]
        ends = sorted((cal[end] - cal["center"]) / (cal["sign"] * cal["ratio"]) for end in ("low", "high"))
        return round(max(ends[0], -180.0), 1), round(min(ends[1], 180.0), 1)

    def _angle(self, servo: str) -> float | None:
        if self.angles is not None:
            return self.angles[servo]
        if self.held[servo] is not None:
            return self.held[servo]
        if servo == "chute":
            cal = self.cal["chute"]
            return cal["released"] if self.station.board.deployed else cal["stowed"]
        gimbal = self.station.board.gimbal
        return None if gimbal is None else float(int(_forward(gimbal[0 if servo == "j6" else 1], self.cal[servo]) + 0.001))      # it cuts to whole degrees

    def view(self) -> dict:
        left = self.unlocked_until - time.monotonic()
        held = {name: bool(self._board_held >> k & 1) for name, k in NUMBER.items()} if self.angles is not None else {name: self.held[name] is not None for name in NUMBER}
        return {
            "known": self.known, "storable": self.storable, "mount": {**self.mount, "range": self.reach}, **{name: {**cal, "calibrated": self.calibrated(name)} for name, cal in self.cal.items()},
            "held": held, "angle": {name: self._angle(name) for name in NUMBER}, "step": 0.1 if self.storable else 1.0,
            "chuteOpen": self.chute_open, "chuteUnlocked": max(0, math.ceil(left)), "steering": self._steering is not None, "powered": self.station.board.powered,
        }


def _forward(angle: float, cal: dict) -> float:
    return cal["center"] + cal["sign"] * cal["ratio"] * angle


def _short(value: float) -> float:
    """Without what 32 bits add at the end."""
    return round(value, 4) if math.isfinite(value) else 0.0
