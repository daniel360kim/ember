"""The ground station: one connection to one board, and everything that is known about it.

Everything here is guarded by one lock, ``changed``, a condition that is notified after every arrival. The thread of
the link brings messages, threads of the server bring commands and ask for views, and a clock looks after what
happens when nothing arrives.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from datetime import datetime
from itertools import takewhile
from pathlib import Path
from typing import Any, Callable

from ember_gs_sim.board import SimBoard
from ember_proto import messages as m
from ember_proto.framing import Frame

from . import checks, rules
from .board import FLYING, STALE, Board
from .commander import Commander, Refused, reason
from .describe import describe, name_of
from .flights import Library
from .gains import Gains
from .link import Link
from .part import confirmed, number
from .ports import find_ports
from .recording import Recorder
from .sdcard import SdCard
from .selftests import SelfTests
from .servos import Servos
from .transport import ReplayTransport, SerialTransport, SimTransport, Transport, TransportError

PING_EVERY = 2.0            # s
_TELEMETRY = (m.MsgType.TELEM_FAST, m.MsgType.TELEM_IMU, m.MsgType.TELEM_STATUS, m.MsgType.TELEM_SERVO)
WORTH_KEEPING = 5.0         # s; a shorter recording in which nothing was armed is thrown away
RADIO_HZ = 20               # how often a board that has just started sends over the radio
AWAY = 5.0                  # s that the cable of the simulated board stays pulled
_QUIET = ("arm", "jog", "servo_hold", "center", "test_seen", "read_gains", "read_servos")     # not worth a line in the log when they work
_AFTERWARDS = {"arm": "Arm", "jog": "Move the nozzle", "center": "Center the nozzle", "servo_hold": "Move a servo", "chute_stow": "Stow the parachute", "run_tests": "Self tests",
               "disarm": "Disarm", "zero": "Set zero", "deploy_test": "Parachute test", "save_servo": "Save calibration", "save_mount": "Save mount",
               "write_gains": "Write gains", "sd_list": "Read the card", "sd_download": "Download", "steering": "Steering check", "chute_unlock": "Unlock parachute servo"}
_PHASES = {"IDLE": ("neutral", "Not armed"), "ARMED": ("warn", "Armed"), "BOOST": ("accent", "Launch"), "COAST": ("accent", "Motor burned out"),
           "APOGEE": ("accent", "Top of the flight"), "DESCENT": ("accent", "Parachute released"), "LANDED": ("ok", "Landed"), "ERROR": ("danger", "The board reports an error")}


class Station:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.library = Library(folder / "flights")
        self.changed = threading.Condition(threading.RLock())
        self.commander = Commander(self.changed, self._write)
        self.link: Link | None = None
        self.session, self.started = 0, datetime.now().astimezone()
        self.viewers = 0            # pages that are open
        self.events: deque[dict] = deque(maxlen=2000)
        self._event_count = 0
        # Commands, answers and results apart from the telemetry, which would push them out within a minute.
        self._telemetry: deque[tuple[int, datetime, str, int, bytes]] = deque(maxlen=400)
        self._talk: deque[tuple[int, datetime, str, int, bytes]] = deque(maxlen=2000)
        self._frame_count = 0
        self.source: str | None = None
        self.label, self.port, self.error = "", None, None
        self.radio = False      # whether the board is reached by radio
        self.flight: str | None = None      # that is replayed
        self.recorder: Recorder | None = None
        self._open = False
        self._sim: SimBoard | None = None
        self._pulled: float | None = None       # since when the cable of the simulated board is
        self._new_board()
        self.gains, self.servos, self.tests, self.sd, self.checks = Gains(self), Servos(self), SelfTests(self), SdCard(self), checks.Checks(self)
        self.parts = (self.gains, self.servos, self.tests, self.sd, self.checks)
        self._commands: dict[str, Callable[..., str]] = {"arm": self.arm, "disarm": self.disarm, "zero": self.zero, "radio_rate": self.radio_rate}
        for part in self.parts:
            self._commands |= part.commands
        self._closing = threading.Event()
        self._plug = threading.RLock()      # one connection is made or ended at a time
        self.connect_by_itself = False      # to a board that is plugged in, until the operator decides about the connection
        for work, name in ((self._keep_time, "clock"), (self._look_out, "ports")):
            threading.Thread(target=work, name=name, daemon=True).start()

    def _new_board(self) -> None:
        self.board = Board()
        self.rtt: float | None = None
        self.radio_hz = RADIO_HZ        # what the board was told since it started, as far as this station knows
        self.armed_at: float | None = None
        self.restarted_at: float | None = None
        self.restarted_in: str | None = None
        self._connected_at = time.monotonic()
        self._met = False               # whether this board has been asked for its settings
        self._flew = self._was_armed = False
        self._arrivals: deque[tuple[float, int]] = deque()      # when, and how many
        self._was_live = False
        self._shown_alerts: set[tuple[str, str]] = set()
        self._pinged = 0.0

    # --- connection ---------------------------------------------------------------------------------------------------

    def connect_serial(self, port: str, baud: int = 115200) -> None:
        def reopen() -> Transport:
            # After flashing, the board may come back under another name. But not as the radio, or the other way round.
            boards = [p.device for p in find_ports() if p.board and p.radio == self.radio]
            device = port if port in boards or len(boards) != 1 else boards[0]
            transport = SerialTransport(device, baud)
            self.port, self.label = device, _label(device)
            return transport

        with self._plug:
            if self.source == "serial" and self.port == port:
                self.disconnect()
            transport = SerialTransport(port, baud)     # what is connected stays so when this one cannot be opened
            self.disconnect()
            self._begin(transport, reopen, "serial", _label(port), port, any(p.radio for p in find_ports() if p.device == port))

    def connect_sim(self, firmware: int = 2) -> None:
        with self._plug:
            self.disconnect()
            if self._sim is None or self._sim.firmware != firmware:
                self._sim = SimBoard(firmware)
            board, self._pulled = self._sim, None

            def reopen() -> Transport:
                if self._pulled is None:
                    return SimTransport(board)
                away = time.monotonic() - self._pulled
                if away < AWAY:
                    raise TransportError(f"The cable of the simulated board is pulled. It is back in {AWAY - away:.0f} s")
                self._pulled = None
                if board.battery:
                    board.advance(away)         # nobody listened to it
                else:
                    board.restart()
                return SimTransport(board)

            self._begin(SimTransport(board), reopen, "sim", "Simulated board" if firmware == 2 else "Simulated board, released firmware", None)

    def connect_replay(self, flight: str, speed: float = 1.0) -> None:
        info, path = self.library.info(flight), self.library.path(flight)
        if info["kind"] != "recording":
            raise TransportError("Only recordings of the ground station can be replayed here. Open the log under Flights instead.")
        with self._plug:
            transport = ReplayTransport(path, speed)
            self.disconnect()
            self._begin(transport, None, "replay", info["name"], None)
            self.flight = flight

    def _look_out(self) -> None:
        """Connect to the board when there is exactly one, now or once it is plugged in."""
        while not self._closing.wait(1.0):
            if not self.connect_by_itself or self.source is not None:
                continue
            boards = [port.device for port in find_ports() if port.board]
            if len(boards) != 1:
                self._say_why(None)
                continue
            with self._plug:
                if not self.connect_by_itself or self.source is not None:
                    continue
                try:
                    self.connect_serial(boards[0])
                except TransportError as e:
                    self._say_why(str(e))

    def _say_why(self, error: str | None) -> None:
        with self.changed:
            if self.source is None and error != self.error:
                self.error = error
                if error:
                    self.log("link", "warn", "There is a board, but it cannot be opened", error)

    def _begin(self, transport: Transport, reopen: Callable[[], Transport] | None, source: str, label: str, port: str | None, radio: bool = False) -> None:
        with self.changed:
            self.session += 1
            session, self.started = self.session, datetime.now().astimezone()
            self.source, self.label, self.port, self.error, self.radio = source, label, port, None, radio
            self._open = True
            self._new_board()
            self.commander.forget()
            self.commander.version = 1
            for part in self.parts:
                part.forget()
            self.checks.begin()
            self._telemetry.clear()
            self._talk.clear()
            self.recorder = None if source == "replay" else Recorder(self.library.folder, "simulated" if source == "sim" else "")
            self.log("link", "neutral", f"Replay of {label}" if source == "replay" else f"Connected to {label}")
            self.link = Link(transport, reopen, lambda frames: self._arrived(session, frames), lambda up, why: self._link_changed(session, up, why))
            self.changed.notify_all()

    def disconnect(self) -> None:
        with self._plug:
            self._disconnect()

    def _disconnect(self) -> None:
        with self.changed:
            link, recorder, source, label = self.link, self.recorder, self.source, self.label
            keep = self._flew if source == "sim" else recorder is not None and (recorder.seconds > WORTH_KEEPING or self._was_armed)
            self.session += link is not None
            self.link = self.recorder = self.source = self.port = self.error = self.flight = None
            self.label, self._open, self.radio = "", False, False
            self._new_board()
            for part in self.parts:
                part.forget()
            self.changed.notify_all()       # whoever waits for an answer need not wait any longer
        if link is not None:
            link.close()                    # not with the lock: its thread may be waiting for it
            if recorder is not None and (path := recorder.close(keep=keep)):
                self.log("app", "ok", f"Recording kept as {path.name}")
            self.log("link", "neutral", f"Replay of {label} closed" if source == "replay" else f"Disconnected from {label}")

    def close(self) -> None:
        self._closing.set()
        self.disconnect()

    # --- what arrives ---------------------------------------------------------------------------------------------------

    def _link_changed(self, session: int, up: bool, why: str | None) -> None:
        with self.changed:
            if session != self.session:
                return
            if up:
                # It may be another board, and even the same one may have been switched off.
                self._met = False
                self.commander.forget()
                self.log("link", "ok", "The port is open again")
            elif self._open:
                self.log("link", "danger", "Connection lost", why or "")
            self._open, self.error = up, why
            self.changed.notify_all()

    def _arrived(self, session: int, frames: list[Frame]) -> None:
        with self.changed:
            if session != self.session:
                return
            now = time.monotonic()
            self._arrivals.append((now, len(frames)))
            for frame in frames:
                self._take(frame, now)
            self.changed.notify_all()

    def _take(self, frame: Frame, now: float) -> None:
        board = self.board
        board.protocol = self.commander.version = frame.version
        if frame.type != m.MsgType.LOG_CHUNK:       # thousands a second, and the log is saved as a file of its own
            self._note("in", frame.raw)
            if self.recorder is not None:
                self.recorder.write(frame.raw)
        message = m.try_decode(frame.type, frame.payload)
        if message is None:
            return
        if not self._met and not isinstance(message, m.Ack):
            self._met = True
            for part in self.parts:
                if part is not self.checks:
                    part.forget()
            if self.source != "replay":
                threading.Thread(target=self._meet, args=(self.session,), name="first questions", daemon=True).start()
        before = board.phase
        match message:
            case m.TelemFast():
                self._news(board.on_fast(message, now), before, now)
            case m.TelemImu():
                board.on_imu(message)
            case m.TelemStatus():
                self._news(board.on_status(message, now), before, now)
            case m.Ack():
                took = self.commander.on_ack(message)
                if message.cmd == m.MsgType.CMD_PING and took is not None:
                    self.rtt = 1000 * took
        for part in self.parts:
            part.heard(message)

    def _news(self, news: str | None, before: str | None, now: float) -> None:
        if news is None or news == "gap":
            return
        if news == "restart":
            self.restarted_at, self.restarted_in, self.armed_at = now, before, None
            self.commander.forget()
            self._met, self.radio_hz = False, RADIO_HZ
            self.log("link", "danger" if before in ("ARMED", *FLYING) else "warn", "The board has started again", f"It was in {before} before." if before else "")
            return
        if news == "ARMED":
            self.armed_at, self._was_armed = now, True
            self.servos.armed()
            self.sd.outdated()
        elif news == "IDLE":
            self.armed_at = None
            self.sd.outdated()
        self._flew |= news in FLYING
        tone, text = _PHASES[news]
        if news == "IDLE" and before == "ARMED":
            text = "Disarmed"
        self.log("phase", tone, text, f"{self.board.altitude:.1f} m" if news in FLYING or news == "LANDED" else "")

    def _meet(self, session: int) -> None:
        """What one wants to know of a board that has just been met. Not in flight."""
        time.sleep(0.15)        # it may be a message that was still in the cable from before a restart
        try:
            with self.changed:
                self.changed.wait_for(lambda: session != self.session or self.board.phase is not None, 3.0)
                if session != self.session or self.board.flying:
                    return
                broken = self.board.phase == "ERROR"
            for part in self.parts:
                part.meet()
            if broken:      # the board only says that something is wrong; its tests say what
                self.tests.run([0, 1])
        except Refused as e:
            with self.changed:
                if session == self.session:
                    self.log("link", "warn", "The board did not tell its settings", str(e))

    # --- the clock -------------------------------------------------------------------------------------------------------

    def _keep_time(self) -> None:
        flushed = 0.0
        while not self._closing.wait(0.1):
            now = time.monotonic()
            with self.changed:
                if self.source is None:
                    continue
                for part in self.parts:
                    part.tick(now)
                if now - flushed >= 1.0 and self.recorder is not None:
                    flushed = now
                    self.recorder.flush()
                live = self.live
                if live != self._was_live and self.board.heard is not None and self.source != "replay":
                    if not live and self._open:
                        self.log("link", "danger" if self.board.armed else "warn", "The board has stopped answering")
                    elif live and self.connected_for > 2:
                        self.log("link", "ok", "The board answers again")
                self._was_live = live
                if live and self.source != "replay" and now - self._pinged > PING_EVERY and not self.sd.listing:
                    self._pinged = now
                    try:
                        self.commander.tell(m.CmdPing())
                    except Refused:
                        pass
                # What is wrong in ERROR is found out only after a moment, so it is told again. The restart has been told where it was noticed.
                shown = {(alert["id"], alert["title"] if alert["id"] == "error" else ""): alert for alert in checks.alerts(self) if alert["id"] != "restart"}
                for key in shown.keys() - self._shown_alerts:
                    self.log("alert", shown[key]["tone"], shown[key]["title"], shown[key]["detail"])
                self._shown_alerts = set(shown)

    # --- commands ---------------------------------------------------------------------------------------------------------

    def _write(self, data: bytes, message: object) -> None:
        if self.link is None or self.source == "replay":
            raise Refused("There is no board to command.")
        try:
            self.link.write(data)
        except TransportError as e:
            raise Refused(f"{e}.") from None
        self._note("out", data)
        if self.recorder is not None:
            self.recorder.write(data)

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict:
        """Carry out a command of the operator, or of the assistant. Returns when the outcome is known."""
        run = self._commands.get(name)
        if run is None:
            return {"ok": False, "message": "There is no such command."}
        try:
            with self.changed:
                if refusal := rules.refusals(self)[name]:
                    raise Refused(refusal)
            message = run(**(args or {}))
        except Refused as e:
            result = {"ok": False, "message": str(e)}
        except (TypeError, ValueError, KeyError) as e:
            result = {"ok": False, "message": f"The command was not understood: {e}"}
        else:
            result = {"ok": True, "message": message}
        told = name in _QUIET or (name == "disarm" and self.board.phase == "IDLE")      # the phase that follows is in the log
        if not told or not result["ok"]:
            title = _AFTERWARDS.get(name, name.replace("_", " ").capitalize())
            self.log("command", "ok" if result["ok"] else "danger", title if result["ok"] else f"{title}: refused", result["message"])
        return result

    def arm(self, confirm: str | None = None) -> str:
        confirmed(confirm, "ARM")
        board, overridden = self.board, self.checks.names()
        # Only once: a second one would be refused, and look like a failure of the first.
        status = self.commander.ask(m.CmdArm(), tries=1, timeout=5.0, until=lambda: board.armed)
        with self.changed:
            if status not in (None, m.AckStatus.OK):
                raise Refused(reason(status, phase=board.phase))
            if not self.changed.wait_for(lambda: board.armed, 2.0):
                raise Refused("The board does not say that it is armed. Watch its phase, and disarm if in doubt.")
        if overridden:
            self.log("app", "warn", f"Armed with {len(overridden)} {'check' if len(overridden) == 1 else 'checks'} overridden", ", ".join(overridden))
        return "Armed. The board waits for the launch."

    def disarm(self) -> str:
        """Again and again until the board says so itself."""
        board = self.board
        if board.flying:
            status = self.commander.ask(m.CmdDisarm())
            if status is not m.AckStatus.OK:
                raise Refused("In flight the board does not disarm: it goes on steering, and releases the parachute at the top.")
        deadline = time.monotonic() + 5.0
        status = None
        while time.monotonic() < deadline and board is self.board:
            answer = self.commander.ask(m.CmdDisarm(), tries=1, timeout=0.5, until=lambda: not board.armed)
            status = status if answer is None else answer
            with self.changed:
                if self.changed.wait_for(lambda: not board.armed, 0.3):
                    return "Disarmed" if board.phase == "IDLE" else f"Not armed, in {board.phase}"
                if board.phase == "LANDED" and status is m.AckStatus.OK:
                    return "The rocket has landed and its log is closed. The board stays in LANDED until it is switched off and on."
                if board.flying:
                    raise Refused("The board takes the rocket to be in flight and does not disarm.")
        raise Refused("The board does not say that it is disarmed. Treat the rocket as armed, and disconnect the battery if you can do so safely.")

    def zero(self) -> str:
        try:
            self.gains.do(m.CmdAltZero())
        except Refused:
            if self.board.sensor_error or self.board.frozen_baro:
                raise Refused("The barometer does not answer, so there is no altitude to set.") from None
            raise
        with self.changed:
            self.board.zeroed()
        return "Zero is here. Leave the rocket still for two seconds while the gyro settles."

    def radio_rate(self, hz: float) -> str:
        hz = int(number(hz, "the rate", 1, 50))
        self.gains.do(m.CmdTelemRate(hz))
        self.radio_hz = hz
        return f"The board sends {hz} times a second over the radio. USB always gets 50."

    def simulate(self, action: dict) -> None:
        """What somebody next to the simulated rocket does."""
        if self.source != "sim" or self._sim is None:
            raise Refused("Only the simulated board can do that.")
        with self.changed:
            link = self.link
        transport = link.transport if link else None
        sim = self._sim
        for name, value in action.items():
            match name, value:
                case "launch", True:
                    sim.launch()
                case "restart", True:
                    sim.restart()
                case "unplug", True:
                    if isinstance(transport, SimTransport):
                        self._pulled = time.monotonic()
                        transport.unplug()
                case "lean", [x, y]:
                    x, y = number(x, "lean", -90, 90), number(y, "lean", -90, 90)
                    sim.lean = (x, y)
                case "battery" | "gauge_fault" | "card" | "imu_fault" | "baro_fault" | "frozen", bool():
                    setattr(sim, name, value)
                case "mount", "xy" | "polar":
                    sim.mount = value
                case _:
                    raise Refused(f"The simulated board cannot do {name}.")

    # --- what is known --------------------------------------------------------------------------------------------------

    @property
    def status(self) -> str:
        if self.link is None:
            return "closed"
        if self.source == "replay" and (transport := self.link.transport) is not None and transport.ended:
            return "closed"
        if not self._open:
            return "lost"
        if self.board.heard is None:
            return "waiting"
        # While the board looks through its card it says nothing, and that is all right.
        return "live" if self.age < (10.0 if self.sd.listing else STALE) else "stale"

    @property
    def live(self) -> bool:
        return self.status == "live"

    @property
    def age(self) -> float:
        return math.inf if self.board.heard is None else time.monotonic() - self.board.heard

    @property
    def rate(self) -> float:
        """Rows of telemetry per second: the board sends 50 over USB, ``radio_hz`` over the radio."""
        rows = self.board.fast.last(2.0)["t"]
        return 0.0 if len(rows) < 2 or not self.live else (len(rows) - 1) / max(rows[-1] - rows[0], 0.02)

    @property
    def connected_for(self) -> float:
        return time.monotonic() - self._connected_at

    @property
    def since_armed(self) -> float:
        return 0.0 if self.armed_at is None else time.monotonic() - self.armed_at

    @property
    def since_restart(self) -> float | None:
        return None if self.restarted_at is None else time.monotonic() - self.restarted_at

    @property
    def foreign(self) -> int | None:
        """Version of a board that we do not understand."""
        return self.link.parser.foreign if self.link else None

    @property
    def problem(self) -> dict | None:
        """Why the board is in ERROR. It only says that one of its two sensors did not answer at the start."""
        if self.board.phase != "ERROR":
            return None
        names = {1: "motion sensor", 0: "barometer"}
        results = {test: self.tests.results.get(test, {}) for test in names}
        dead = [test for test, result in results.items() if result.get("verdict") == "fail"]
        again = "Then switch the board off and on, because it looks for its sensors only when it starts."
        if dead:
            who = " and ".join(names[test] for test in dead)
            said = "; ".join(f"“{results[test]['detail']}”" for test in dead if results[test].get("detail"))
            return {"title": f"The {who} {'do' if len(dead) > 1 else 'does'} not answer",
                    "detail": f"{f'The board says {said}. ' if said else ''}Check the solder joints and the SPI lines of the {who}. {again}"}
        if all(result.get("verdict") == "pass" for result in results.values()):
            return {"title": "A sensor failed when the board started", "detail": "Both answer now. Switch the board off and on."}
        return {"title": "A sensor did not answer when the board started", "detail": "Asking the board which one."}

    def view(self) -> dict:
        """The state of ``types.ts``."""
        with self.changed:
            board, link = self.board, self.link
            transport = link.transport if link else None
            replay = transport if isinstance(transport, ReplayTransport) else None
            parser = link.parser if link else None
            recorder = self.recorder
            sim = self._sim if self.source == "sim" else None
            age = None if board.heard is None else round(self.age, 1)
            return {
                "link": {
                    "status": self.status, "source": self.source, "label": self.label, "port": self.port, "error": self.error, "rate": round(self.rate),
                    "age": 0.0 if age is not None and age < 0.5 else age, "rtt": None if self.rtt is None else round(self.rtt, 1),
                    "errors": {"crc": parser.crc_errors, "version": parser.version_errors, "length": parser.length_errors} if parser else {"crc": 0, "version": 0, "length": 0},
                    "protocol": board.protocol, "progress": {"time": round(replay.time, 1), "duration": round(replay.duration, 1)} if replay else None, "flight": self.flight,
                },
                "board": {**board.view(), "problem": self.problem}, "can": rules.refusals(self), "alerts": checks.alerts(self), "checks": self.checks.view(),
                "servos": self.servos.view(), "gains": self.gains.view(), "tests": self.tests.view(), "sd": self.sd.view(),
                "recording": None if recorder is None or (recorder.path is None and recorder.error is None) else {
                    "id": recorder.path.name if recorder.path else "", "name": recorder.path.name if recorder.path else "", "seconds": int(recorder.seconds),
                    "bytes": recorder.bytes // 1024 * 1024, "error": recorder.error},
                "sim": None if sim is None else {
                    "nozzle": [round(v, 2) + 0.0 for v in sim.nozzle], "chute": {"angle": round(sim.chute_angle, 1), "released": sim.chute_released},
                    "lean": [round(v, 1) + 0.0 for v in sim.lean], "battery": sim.battery, "card": sim.card, "mount": sim.mount,
                    "fault": "imu" if sim.imu_fault else "baro" if sim.baro_fault else "frozen" if sim.frozen else "gauge" if sim.gauge_fault else None},
            }

    # --- logs ------------------------------------------------------------------------------------------------------------

    def log(self, kind: str, tone: str, text: str, detail: str = "") -> None:
        with self.changed:
            self._event_count += 1
            t = self.board.t
            self.events.append({"n": self._event_count, "at": datetime.now().astimezone().isoformat(timespec="milliseconds"), "t": None if t is None else round(t, 2),
                                "kind": kind, "tone": tone, "text": text, "detail": detail})

    def events_since(self, n: int) -> list[dict]:
        with self.changed:
            return [event for event in self.events if event["n"] > n] if self._event_count > n else []

    def _note(self, direction: str, raw: bytes) -> None:
        self._frame_count += 1
        (self._telemetry if raw[3] in _TELEMETRY else self._talk).append((self._frame_count, datetime.now().astimezone(), direction, raw[3], raw))

    def frames_since(self, n: int) -> tuple[int, list[dict]]:
        """In order. Of the telemetry only the newest."""
        with self.changed:
            if self._frame_count <= n:
                return n, []
            new = sorted(entry for frames in (self._telemetry, self._talk) for entry in takewhile(lambda entry: entry[0] > n, reversed(frames)))
            end = self._frame_count
        return end, [{"n": count, "at": at.isoformat(timespec="milliseconds"), "direction": direction, "type": name_of(kind), "text": describe(kind, raw[5:-2]), "hex": raw.hex(" ")}
                     for count, at, direction, kind, raw in new]


def _label(device: str) -> str:
    port = next((p for p in find_ports() if p.device == device), None)
    return f"{'Teensy' if port is None or port.board else port.name} on {device}"
