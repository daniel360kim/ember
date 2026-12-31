"""The self tests that are built into the firmware, one after the other."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from ember_proto import messages as m

from .commander import Refused, reason
from .part import Part


@dataclass(frozen=True)
class Test:
    id: int
    name: str               # as the firmware calls it
    title: str
    about: str
    group: str
    help: str
    seconds: float = 2.0    # that it may take
    actuator: bool = False  # moves or sounds, and passes whether or not it did


TESTS = (
    Test(0, "baro read", "Barometer", "Reads pressure and temperature once and checks that they are possible.", "Sensors",
         "Check the solder joints of the barometer (U3) and that nothing else drives the SPI lines. The board looks for it only when it starts, so switch it off and on after a repair."),
    Test(1, "imu read", "Motion sensor", "Reads acceleration and rotation once. At rest the acceleration has to be about 9.8 m/s².", "Sensors",
         "Keep the rocket still during this test. If it still fails, check the solder joints of the motion sensor, then switch the board off and on."),
    Test(5, "baro interrupt", "Barometer signal", "Waits for the barometer to announce a new value on its own wire.", "Sensors",
         "The sensor answers but its interrupt pin does not reach the Teensy. Check the INT connection."),
    Test(6, "imu interrupt", "Motion sensor signal", "Waits for the motion sensor to announce a new value on its own wire.", "Sensors",
         "The sensor answers but its interrupt pin does not reach the Teensy. Without it the attitude is not updated: do not fly."),
    Test(4, "rails", "Supply voltages", "Compares the 3.3 V and 5 V supplies with their limits and shows all four.", "Power",
         "The four numbers are battery, 6 V, 5 V and 3.3 V. Look for a short or a regulator that gets hot."),
    Test(2, "sd card", "SD card", "Whether a card was found when the board started.", "Storage and radio",
         "Push the card in until it clicks, format it as FAT32 or exFAT, and switch the board off and on."),
    Test(7, "sd bench", "SD card speed", "Writes 256 KB. The log needs a card that takes at least 1 MB/s.", "Storage and radio",
         "Use a faster card (class 10 or better). A slow one loses parts of the flight log.", 15.0),
    Test(3, "radio init", "Radio", "Whether the radio module answers. It is not needed on USB.", "Storage and radio",
         "Without a radio module this fails, and that is fine as long as you use USB."),
    Test(8, "gimbal sweep", "Nozzle", "Moves the nozzle to both sides, first in x and then in y.", "Actuators",
         "Servos need the battery. If the nozzle moves the wrong way or stops early, calibrate the servos.", 10.0, True),
    Test(9, "buzzer", "Buzzer", "Three chirps.", "Actuators", "Check the polarity of the buzzer.", 4.0, True),
    Test(10, "led cycle", "Status light", "Red, green, blue, white.", "Actuators", "Check the solder joints of the light.", 5.0, True),
)
_BY_ID = {test.id: test for test in TESTS}
FIRST_ACTUATOR = 8


def title_of(test: int) -> str:
    return _BY_ID[test].title if test in _BY_ID else f"test {test}"


_VERDICTS = {m.TestVerdict.PASS: "pass", m.TestVerdict.FAIL: "fail", m.TestVerdict.SKIP: "skip", m.TestVerdict.RUNNING: "running"}


class SelfTests(Part):
    def __init__(self, station) -> None:
        super().__init__(station)
        self._runner: threading.Thread | None = None
        self.forget()

    @property
    def commands(self):
        return {"run_tests": self.run, "stop_tests": self.stop, "test_seen": self.answer}

    def forget(self) -> None:
        interrupted = getattr(self, "running", None)
        self.results: dict[int, dict] = {}
        self.queue: list[int] = []
        self.running: int | None = None
        if interrupted is not None:
            self._conclude(interrupted, "lost", "The board started again during this test. That can mean that it draws too much current.")

    def _conclude(self, test: int, verdict: str, detail: str) -> None:
        t = self.station.board.t if self.station.board else None
        self.results[test] = {"verdict": verdict, "detail": detail, "t": None if t is None else round(t, 1), "seen": None}
        if verdict != "running":
            tone = {"pass": "ok", "skip": "neutral"}.get(verdict, "danger")
            self.station.log("test", tone, f"{_BY_ID[test].title}: {verdict}", detail)

    def heard(self, message: object) -> None:
        # The listing of the tests has the same form as a result, but answers another command, which we never send.
        if isinstance(message, m.TestResult) and message.test_id == self.running:
            verdict = _VERDICTS.get(message.verdict, "fail")
            if verdict == "running":
                self.results[message.test_id]["detail"] = message.detail
            elif message.test_id == FIRST_ACTUATOR and verdict == "pass":
                self._conclude(message.test_id, verdict, "The sweep is over")      # the text of the firmware is cut off in the middle of a word
            else:
                self._conclude(message.test_id, verdict, message.detail)

    def run(self, ids: list[int] | None = None) -> str:
        """All of them without ``ids``; in ERROR all that the board can run then."""
        broken = self.station.board.phase == "ERROR"
        wanted = [test.id for test in TESTS if (test.id in ids if ids is not None else not (broken and test.actuator))]
        if not wanted:
            raise Refused("There is no such test.")
        with self.station.changed:
            if broken and any(test >= FIRST_ACTUATOR for test in wanted):
                raise Refused("While the board is in ERROR it moves nothing. The tests of the sensors work.")
            self.queue += [test for test in wanted if test not in self.queue and test != self.running]
            if self._runner is None or not self._runner.is_alive():
                self._runner = threading.Thread(target=self._work, args=(self.station.board,), name="self tests", daemon=True)
                self._runner.start()
        return "Running" if len(wanted) == 1 else f"Running {len(wanted)} tests"

    def _work(self, board) -> None:
        station = self.station
        while True:
            with station.changed:
                if not self.queue or station.board is not board:
                    self._runner = None
                    return
                test = _BY_ID[self.queue.pop(0)]
                self.running = test.id
                self._conclude(test.id, "running", "")
            try:
                self._one(test)
            except Refused as e:
                with station.changed:
                    if self.running == test.id:
                        self._conclude(test.id, "refused", str(e))
            finally:
                with station.changed:
                    if self.running == test.id:
                        self.running = None

    def _one(self, test: Test) -> None:
        def over() -> bool:
            return self.running != test.id or self.results[test.id]["verdict"] != "running"

        # The first tests answer before they acknowledge. Another test may still be finishing.
        for _ in range(8):
            status = self.station.commander.ask(m.CmdTestRun(test.id), tries=1, timeout=3.0, until=over)
            if status is not m.AckStatus.BUSY:
                break
            time.sleep(0.5)
        with self.station.changed:
            if over():
                return
            if status is not m.AckStatus.OK:
                self._conclude(test.id, "lost" if status is None else "refused", reason(status, phase=self.station.board.phase))
            elif not self.station.changed.wait_for(over, test.seconds):
                self._conclude(test.id, "lost", "The board acknowledged the test but never said how it ended.")

    def stop(self) -> str:
        with self.station.changed:
            self.queue.clear()
        return "The test that is running finishes; no other follows."

    def answer(self, id: int, seen: bool) -> str:
        with self.station.changed:
            if id not in self.results or not _BY_ID[id].actuator:
                raise Refused("Run this test first.")
            self.results[id]["seen"] = bool(seen)
        return "Noted"

    @property
    def failed(self) -> list[str]:
        """What stands against flying. The radio is not needed."""
        return [test.title for test in TESTS if (result := self.results.get(test.id)) and test.name != "radio init"
                and (result["verdict"] in ("fail", "refused", "lost") or result["seen"] is False)]

    @property
    def missing(self) -> list[str]:
        """What has not run, and what nobody has watched: the board passes the tests of its actuators whether or not anything moved."""
        def open(test: Test, result: dict) -> bool:
            return result.get("verdict") in (None, "running") or (test.actuator and result["verdict"] == "pass" and result["seen"] is None)

        return [test.title for test in TESTS if test.name != "radio init" and open(test, self.results.get(test.id, {}))]

    def view(self) -> dict:
        nothing = {"verdict": None, "detail": "", "t": None, "seen": None}
        return {
            "list": [{"id": test.id, "name": test.name, "title": test.title, "about": test.about, "group": test.group, "actuator": test.actuator,
                      "help": test.help, **self.results.get(test.id, nothing)} for test in TESTS],
            "running": self.running, "queue": list(self.queue),
        }
