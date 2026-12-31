"""What would be refused now, and why. The one place that knows; pages only show what it says.

Most of it is what the firmware refuses, said before it is asked and with a reason, which the firmware does not
give. Checks that are only advice are in ``checks.py``: they never stand in the way. What the station itself refuses,
for a reason that is a check, gives way when the operator overrides that check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .station import Station

COMMANDS = (
    "arm", "disarm", "zero", "jog", "center", "servo_hold", "chute_unlock", "chute_lock", "chute_stow", "deploy_test", "save_servo", "save_mount",
    "read_servos", "steering", "read_gains", "write_gains", "run_tests", "stop_tests", "test_seen", "sd_list", "sd_download", "sd_cancel", "radio_rate",
)
_MOVES = ("jog", "center", "servo_hold", "chute_unlock", "chute_stow", "deploy_test", "save_servo", "save_mount", "steering")
_STOPS = ("chute_lock", "stop_tests", "sd_cancel", "test_seen")        # always possible; they ask nothing of the board
_CARD = ("sd_list", "sd_download")


def refusals(station: Station) -> dict[str, str | None]:
    """By command; None when it is allowed."""
    if everywhere := _no_board(station):
        return {name: None if name in _STOPS else everywhere for name in COMMANDS}
    board = station.board
    if board.heard is None:
        return {name: None if name in _STOPS else "Waiting for the first message from the board." for name in COMMANDS}
    out: dict[str, str | None] = dict.fromkeys(COMMANDS)
    if not station.live:
        # Disarming a board that has just gone quiet is worth trying. Everything else waits until it is there again.
        return {name: None if name in _STOPS or name == "disarm" else "The board has stopped answering." for name in COMMANDS}

    on_the_ground = _not_on_the_ground(board.phase)
    for name in _MOVES:
        out[name] = on_the_ground
    out["arm"] = _arm(station)
    out["zero"] = _armed(board.phase, "The altitude is set to zero on the ground, before arming.")
    out["write_gains"] = None if board.phase in ("IDLE", "ERROR") else "Gains can only be changed on the ground, before arming."
    out["run_tests"] = _armed(board.phase, "Tests run only while the board is not armed.") or (
        "Wait until the download is over." if station.sd.transfer is not None else None)
    for name in _CARD:
        out[name] = _armed(board.phase, "The board reads its card only while it is not armed.") or _card(station)
    if board.phase == "LANDED":
        out["arm"] = out["arm"] or _LANDED
    return out


_LANDED = "The board stays in LANDED until it is switched off and on. Then its log can be read and it can be armed again."


def _no_board(station: Station) -> str | None:
    match station.source, station.status:
        case None, _:
            return "Connect the flight computer first."
        case "replay", _:
            return "This is a recording. There is no board to command."
        case _, "lost" | "closed":
            return "The connection is lost. The station tries to get it back."
    return None


def _not_on_the_ground(phase: str | None) -> str | None:
    match phase:
        case "IDLE":
            return None
        case "ERROR":
            return "The board is in ERROR and moves nothing. See what is wrong on the Preflight page."
        case "ARMED":
            return "Servos can be moved only while the board is not armed. Disarm first."
        case "LANDED":
            return _LANDED
    return "In flight the board alone moves the servos."


def _armed(phase: str | None, sentence: str) -> str | None:
    """The firmware counts LANDED as armed."""
    if phase == "LANDED":
        return _LANDED
    return None if phase in ("IDLE", "ERROR") else sentence


def _arm(station: Station) -> str | None:
    board = station.board
    match board.phase:
        case "IDLE":
            pass
        case "ERROR":
            return "A sensor did not answer when the board started, so it cannot be armed. The board itself refuses, and an override does not help. The Preflight page says which one."
        case "ARMED":
            return "The board is armed already."
        case "LANDED":
            return _LANDED
        case _:
            return "The rocket is in flight."
    if board.sensor_error:
        return "A sensor did not answer when the board started, so the board refuses to be armed, and an override does not help. Repair it and switch the board off and on."
    if station.servos.chute_open and not station.checks.overrides("chute"):
        return "The parachute servo does not stand where it holds the parachute. Stow it first, or override that check on the Preflight page."
    if station.sd.transfer is not None or station.sd.listing:
        return "Wait until the card has been read."
    if station.tests.running is not None:
        return "Wait until the test is over."
    return None


def _card(station: Station) -> str | None:
    if not station.board.sd_card:
        return "The board found no SD card when it started. Put one in, then switch the board off and on."
    if station.sd.transfer is not None or station.sd.listing:
        return "The card is being read."
    if station.tests.running is not None:
        return "Wait until the test is over."
    return None
