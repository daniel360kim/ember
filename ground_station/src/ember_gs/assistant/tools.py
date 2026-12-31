"""What the assistant can do.

Every command goes through ``Station.command``, so the same rules hold for it as for the pages. What can hurt somebody
or is kept on the board is only proposed: the operator answers a question on the screen, and has to type the word
himself or herself where the pages want one. The model never sees the word as something that it could send.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ..core.rules import refusals

if TYPE_CHECKING:
    from ..core.station import Station

#: Puts a question to the operator: title, detail, the word that has to be typed, and what says why it can no longer be answered.
#: Returns why it was not allowed, None when it was.
Ask = Callable[[str, str, "str | None", Callable[[], "str | None"]], "str | None"]

_NUMBER = {"type": "number"}
_WATCHED = {"altitude": "m", "climb": "m/s", "tilt": "deg", "gyro": "deg/s", "accel": "g", "battery": "V"}
_PARTS = ("link", "board", "alerts", "checks", "servos", "gains", "tests", "sd", "recording")


def _tool(name: str, description: str, **properties: dict) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}


TOOLS = [
    _tool("look", "Read one part of what the ground station knows now. board: phase, altitude, lean, voltages, and why it is in ERROR. checks: what is not in order before a flight. "
          "servos: mount, calibration, limits and angles. tests: results of the self tests. Also says which commands would be refused now, and why.",
          part={"type": "string", "enum": list(_PARTS)}),
    _tool("read_log", "The newest entries of the event log: phases, commands with their outcome, alerts, lost connections. Use it to find out what has happened.",
          count={"type": "integer", "description": "1 to 100"}),
    _tool("watch", "Measure one value for some seconds and get its lowest, highest, mean, first and last value. For questions such as whether something drifts or holds still.",
          value={"type": "string", "enum": list(_WATCHED)}, seconds={"type": "integer", "description": "1 to 30"}),
    _tool("run_tests", "Run self tests of the board and wait for the results. 0 barometer, 1 motion sensor, 2 SD card, 3 radio, 4 supply voltages, 5 barometer signal, 6 motion sensor signal, "
          "7 SD card speed. These move nothing. 8 sweeps the nozzle, 9 sounds the buzzer, 10 changes the light; the operator has to watch those.",
          ids={"type": "array", "items": {"type": "integer", "enum": list(range(11))}}),
    _tool("move_nozzle", "Move the nozzle to an angle in x and y, deg, by the calibration. 0 and 0 center it.", x=_NUMBER, y=_NUMBER),
    _tool("hold_servo", "Move one nozzle servo to a servo angle, deg, past the calibration. It stays there until the nozzle is moved.",
          servo={"type": "string", "enum": ["j6", "j7"]}, angle=_NUMBER),
    _tool("write_gains", "Propose controller gains for one axis. The operator allows it, then they are written and read back. The board forgets them when it is switched off.",
          axis={"type": "string", "enum": ["x", "y"]}, kp=_NUMBER, ki=_NUMBER, kd=_NUMBER),
    _tool("save_nozzle_servo", "Propose a calibration for one nozzle servo. The operator allows it, then the board keeps it. Servo angle = center + sign * ratio * angle of the mount; "
          "low and high are limits that the servo never passes. Read the present one first and give all values.",
          servo={"type": "string", "enum": ["j6", "j7"]}, center=_NUMBER, ratio=_NUMBER, sign={"type": "integer", "enum": [-1, 1]}, low=_NUMBER, high=_NUMBER),
    _tool("set_zero", "Set the altitude to zero here and let the gyro settle. The rocket has to stand still for two seconds."),
    _tool("stow_parachute", "Move the parachute servo back to where it holds the parachute."),
    _tool("list_flights", "The recordings and SD logs on this computer, newest first, with duration, highest altitude, phases and damage that was found."),
    _tool("read_flight", "Figures of one flight for each of its phases: times, altitude, climb rate, tilt, spin rate, acceleration and how much the nozzle moved.",
          id={"type": "string", "description": "From list_flights"}),
    _tool("list_card", "List the logs on the SD card of the board."),
    _tool("download_log", "Download a log from the SD card and check it. Then it is in list_flights.", index={"type": "integer", "description": "From list_card"}),
    _tool("disarm", "Disarm the board now. Always allowed. Use it at once when the operator wants the rocket safe."),
    _tool("propose_arming", "Ask the operator to arm the board. They have to type a word. Only when they have asked for it in this conversation."),
    _tool("propose_parachute_test", "Ask the operator to test the parachute servo: it releases for three seconds. They have to type a word. Only when they have asked for it in this conversation."),
]


class ToolFailed(Exception):
    """What the model is told instead of a result."""


class Toolbox:
    def __init__(self, station: Station, ask: Ask, stopped: Callable[[], bool]) -> None:
        self.station, self.ask, self.stopped = station, ask, stopped

    def run(self, name: str, args: dict | None) -> str:
        wanted = next((tool["input_schema"]["required"] for tool in TOOLS if tool["name"] == name), None)
        if wanted is None:
            raise ToolFailed(f"There is no tool {name}.")
        if args is None or set(args) != set(wanted):
            raise ToolFailed(f"The input has to be an object with {', '.join(wanted) or 'nothing in it'}.")
        return getattr(self, f"_{name}")(**args)

    def _command(self, name: str, **args: Any) -> str:
        result = self.station.command(name, args)
        if not result["ok"]:
            raise ToolFailed(result["message"])
        return result["message"]

    def _allowed(self, command: str, title: str, detail: str, word: str | None = None) -> None:
        """Ask the operator, unless the station would refuse anyway."""
        def refusal() -> str | None:
            with self.station.changed:
                return refusals(self.station)[command]

        if why := refusal() or self.ask(title, detail, word, refusal):
            raise ToolFailed(why)

    # --- looking ----------------------------------------------------------------------------------------------------------

    def _look(self, part: str) -> str:
        if part not in _PARTS:
            raise ToolFailed(f"The parts are {', '.join(_PARTS)}.")
        view = self.station.view()
        refused = {name: why for name, why in view["can"].items() if why}
        return _json({"status": view["link"]["status"], "source": view["link"]["source"], part: view[part], "refused_now": refused})

    def _read_log(self, count: int) -> str:
        rows = self.station.events_since(0)[-max(1, min(int(count), 100)):]
        return "\n".join(f"{row['at'][11:19]} {row['kind']}: {row['text']}{' | ' + row['detail'] if row['detail'] else ''}" for row in rows) or "Nothing has happened yet."

    def _watch(self, value: str, seconds: int) -> str:
        if value not in _WATCHED:
            raise ToolFailed(f"The values are {', '.join(_WATCHED)}.")
        station, seconds = self.station, max(1, min(int(seconds), 30))
        if not station.live:
            raise ToolFailed("Nothing arrives from the board.")
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not self.stopped():
            time.sleep(0.1)
        with station.changed:
            rows = (station.board.slow if value == "battery" else station.board.fast).last(seconds)
        y = np.linalg.norm([rows[f"{value}_{axis}"] for axis in "xyz"], axis=0) if value in ("gyro", "accel") else rows[value]
        y = y[np.isfinite(y)]
        if not len(y):
            raise ToolFailed("Nothing arrived in that time.")
        return (f"{value} over {seconds} s in {_WATCHED[value]}, {len(y)} samples: lowest {y.min():.3f}, highest {y.max():.3f}, mean {y.mean():.3f}, "
                f"standard deviation {y.std():.3f}, first {y[0]:.3f}, last {y[-1]:.3f}")

    # --- doing ------------------------------------------------------------------------------------------------------------

    def _run_tests(self, ids: list[int]) -> str:
        self._command("run_tests", ids=ids)
        tests = self.station.tests
        while not self.stopped():
            with self.station.changed:
                view = tests.view()
            if view["running"] is None and not view["queue"]:
                return "\n".join(f"{test['title']}: {test['verdict']} {test['detail']}{'. ' + test['help'] if test['verdict'] == 'fail' else ''}" for test in view["list"] if test["id"] in ids)
            time.sleep(0.1)
        return "Stopped."

    def _move_nozzle(self, x: float, y: float) -> str:
        return self._command("jog", x=x, y=y)

    def _hold_servo(self, servo: str, angle: float) -> str:
        if servo not in ("j6", "j7"):       # the parachute is only for the operator
            raise ToolFailed("Only j6 and j7.")
        return self._command("servo_hold", servo=servo, angle=angle)

    def _write_gains(self, axis: str, kp: float, ki: float, kd: float) -> str:
        now = self.station.view()["gains"][axis] or {}
        self._allowed("write_gains", f"Write gains for {axis.upper()}?", "\n".join(f"{name}: {now.get(name, '?')} → {value:g}" for name, value in (("kp", kp), ("ki", ki), ("kd", kd))))
        return self._command("write_gains", **{axis: {"kp": kp, "ki": ki, "kd": kd}})

    def _save_nozzle_servo(self, servo: str, center: float, ratio: float, sign: int, low: float, high: float) -> str:
        now = self.station.view()["servos"][servo]
        new = {"center": center, "ratio": ratio, "sign": sign, "low": low, "high": high}
        self._allowed("save_servo", f"Save a calibration for {servo.upper()}?", "\n".join(f"{name}: {now[name]:g} → {value:g}" for name, value in new.items() if now[name] != value) or "Nothing changes.")
        return self._command("save_servo", servo=servo, **new)

    def _set_zero(self) -> str:
        return self._command("zero")

    def _stow_parachute(self) -> str:
        return self._command("chute_stow")

    def _disarm(self) -> str:
        return self._command("disarm")

    def _propose_arming(self) -> str:
        checks = [check for check in self.station.view()["checks"]["auto"] if check["status"] in ("fail", "warn")]
        found = "\n".join(f"{check['title']}{' (overridden)' if check['override']['on'] else ''}: {check['detail'] or check['value']}" for check in checks) or "Every automatic check is in order."
        self._allowed("arm", "Arm the rocket?", "Armed, the board waits for the launch. From then on it steers, and releases the parachute at the top by itself.\n\n" + found, "ARM")
        return self._command("arm", confirm="ARM")

    def _propose_parachute_test(self) -> str:
        self._allowed("deploy_test", "Test the parachute servo?", "It releases the parachute and goes back after three seconds. Keep hands and face away.", "DEPLOY")
        return self._command("deploy_test", confirm="DEPLOY")

    # --- flights ------------------------------------------------------------------------------------------------------------

    def _list_flights(self) -> str:
        flights = self.station.library.list(busy=self.station.recorder.path if self.station.recorder else None)
        return _json([{key: value for key, value in flight.items() if key != "size"} for flight in flights[:40]])

    def _read_flight(self, id: str) -> str:
        try:
            info, columns = self.station.library.info(id), self.station.library.load(id).columns
        except KeyError:
            raise ToolFailed("There is no such flight.") from None
        except ValueError as e:
            raise ToolFailed(str(e)) from None
        starts = info["phases"][:20]
        out = {"name": info["name"], "simulated": info["simulated"], "problems": info["problems"], "notes": info["notes"], "phases": []}
        t = columns["t"]
        for k, phase in enumerate(starts):
            end = starts[k + 1]["t"] if k + 1 < len(starts) else t[-1] + 1
            rows = {name: values[(t >= phase["t"]) & (t < end) & np.isfinite(columns["phase"])] for name, values in columns.items()}
            if len(rows["t"]):
                out["phases"].append({"phase": phase["phase"], "from_s": phase["t"], "seconds": round(float(rows["t"][-1] - rows["t"][0]), 2),
                                      **{name: _spread(values) for name, values in (
                                          ("altitude_m", rows["altitude"]), ("climb_mps", rows["climb"]), ("tilt_deg", rows["tilt"]), ("spin_rate_dps", rows["gyro_z"]),
                                          ("accel_z_g", rows["accel_z"]), ("nozzle_x_deg", rows["gimbal_x"]), ("nozzle_y_deg", rows["gimbal_y"]))}})
        return _json(out)

    def _list_card(self) -> str:
        self._command("sd_list")
        return _json(self.station.view()["sd"]["files"])

    def _download_log(self, index: int) -> str:
        said = self._command("sd_download", index=index)
        while not self.stopped():
            sd = self.station.view()["sd"]
            if sd["transfer"] is None:
                if sd["error"]:
                    raise ToolFailed(sd["error"])
                flight = next((file["flight"] for file in sd["files"] or [] if file["index"] == index), None)
                return f"Downloaded and checked. Its id is {flight}." if flight else said
            time.sleep(0.2)
        return "It goes on downloading."


def _spread(values: np.ndarray) -> dict | None:
    values = values[np.isfinite(values)]
    return {"first": round(float(values[0]), 2), "last": round(float(values[-1]), 2), "low": round(float(values.min()), 2), "high": round(float(values.max()), 2)} if len(values) else None


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
