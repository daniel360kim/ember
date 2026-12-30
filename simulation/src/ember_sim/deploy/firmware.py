"""The flight computer's own code as a controller of the simulator: software in the loop.

::

    controller = FirmwareController.from_spec(FirmwareSpec(), vehicle, dt=0.01)

``firmware/flight_computer`` keeps nearly everything that decides something in C++ files without any
hardware access. They are compiled here for this machine. What ``main.cpp`` does with them, which
detector it asks in which state for example, is cut out of its text and compiled along, inside of
``flight_computer.cpp``. So what flies is the attitude filter at the rate of the IMU, and the event
detectors, the state machine, the controller and the slew limit at 1 kHz, as they are in the
repository, including what somebody changed there a minute ago.

The flight computer is armed when the simulation starts. It steers only after its own launch
detector has fired, and only until it believes to have seen the apogee. Then it lets the parachute go,
whatever the rocket is doing.
"""

from __future__ import annotations

import ctypes
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ..control.base import Controller, NavState, Orders, Reference
from ..control.linearize import reference_plant, require_gimbal, rows, steered_window, vertical_flight
from ..core.math3d import quat_exp
from ..core.state import S
from ..dynamics.compiled import call_rows, entry
from ..dynamics.interfaces import NEVER
from ..spec.control import FirmwareSpec
from ..spec.vehicle import Gimbal
from .convention import ctrl_fields, nozzle_command
from .cpp import CppSource
from .native import BuildError, Library, build_library, find_compiler

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

#: ``proto::FlightState`` in firmware/flight_computer/include/protocol.h, in its order.
STATES = ("IDLE", "ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED", "ERROR")

_LANDMARK = Path("src", "control", "controller.h")      # what a folder needs to have to be the firmware
_MODULES = ("control/*.cpp", "flight/*.cpp", "drivers/bmp388_compensate.cpp")   # files in src/ that need no hardware
_SHIM = Path(__file__).with_name("flight_computer.cpp")

#: What ``flight_computer.cpp`` includes of ``main.cpp``: file name to patterns, whose groups are the pieces. Matching
#: braces are found by their indentation, which clang-format takes care of. Of ``loop()`` these are whole blocks, so
#: that nothing added to them is missed; only the block that writes the log is left out.
_CUTS = {
    "main_state.inc": [r"^(struct \{\n(?:(?: [^\n]*)?\n)*\} g_state;)$"],
    "main_functions.inc": [rf"^({head}\(.*?^\}})$" for head in ("bool Armed", "bool TvcActive", "bool DeployFlightPrecondition", "void OnTransition")],
    "main_imu.inc": [r"^  if \(g_imu_drdy\) \{\n(.*?)^  \}$"],
    "main_baro.inc": [r"^  if \(g_state\.baro_ok && digitalReadFast\(pins::INT_BARO\)\) \{\n(.*?)^  \}$"],
    "main_control.inc": [r"^  if \(s_control_timer >= kControlPeriodUs\) \{\n(.*?)^    if \(g_logger\.logging\(\)\) \{\n.*?^    \}\n(.*?)^  \}$"],
}
_PERIOD = r"(?<=s_control_timer >= )(\d+)"         # us between two control ticks
_CONTROLLERS = r"^ctrl::(?!MahonyFilter )(\w+) (g_\w+);"     # among the globals
_STEERS = r"= (g_\w+)\.Update\(ci, dt\);"         # the one that moves the nozzle
_SHARED = r"\bstatic (?!elapsedMicros |const)[^;]*;"


def find_firmware(source: str | Path | None = None) -> Path:
    """The folder ``firmware/flight_computer``: the given one, or else that of the checkout this program
    belongs to, or the current folder."""
    if source is not None:
        folder = Path(source).expanduser().resolve()
        if not (folder / _LANDMARK).is_file():
            raise FileNotFoundError(f"{folder} is not the firmware: it has no {_LANDMARK}. Give the path of firmware/flight_computer")
        return folder
    for parent in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents):
        if (parent / "firmware" / "flight_computer" / _LANDMARK).is_file():
            return parent / "firmware" / "flight_computer"
    raise FileNotFoundError("the sources of the flight computer are not next to the simulation; give the path of firmware/flight_computer")


@dataclass(frozen=True)
class FirmwareStatus:
    """Whether the flight computer's code can fly here."""

    source: str | None          # folder it was found in
    compiler: str | None        # command
    problem: str | None         # what is in the way, None if it flies


def firmware_status(source: str | Path | None = None) -> FirmwareStatus:
    """Look for sources and compiler, and build the library. The first time that takes some seconds."""
    compiler = find_compiler()
    folder = None
    try:
        folder = find_firmware(source)
        load_flight_computer(folder)
    except (FileNotFoundError, BuildError) as e:
        return FirmwareStatus(str(folder) if folder else None, compiler[0] if compiler else None, str(e))
    return FirmwareStatus(str(folder), compiler[0], None)


def load_flight_computer(folder: Path, policy: CppSource | None = None) -> Library:
    """The firmware in ``folder``, compiled if it has changed since the last time.

    ``policy`` takes the place of the controller that steers in ``main.cpp``. That is the PID, unless
    somebody has installed another one.
    """
    source = folder / "src"
    if policy and (source / "control" / f"{policy.stem}.h").exists():
        raise BuildError(f"the firmware in {folder} has a {policy.class_name} already; export the policy as a class of another name")
    files = {_SHIM.name: _SHIM.read_text(encoding="utf-8"), **_parts_of_main((source / "main.cpp").read_text(encoding="utf-8"), policy),
             **(policy.files if policy else {})}
    try:
        library = build_library("firmware", files, sources=[file for pattern in _MODULES for file in sorted(source.glob(pattern))],
                                include=(source, source / "control", folder / "include"), flags=("-fno-access-control",))
    except BuildError as e:
        raise BuildError(f"{e}. If main.cpp uses something new, {_SHIM.name} of the simulator needs a stand-in for it") from None
    library.functions.flight_computer_layout.restype = ctypes.c_char_p
    return library


def _parts_of_main(main: str, policy: CppSource | None) -> dict[str, str]:
    """The files that ``flight_computer.cpp`` includes, cut out of ``main.cpp``."""
    def groups(pattern: str, text: str) -> tuple[str, ...]:
        found = re.search(pattern, text, re.DOTALL | re.MULTILINE)
        if found is None:
            raise BuildError(f"main.cpp of the firmware has been rearranged: there is nothing like {pattern!r} in it any more. "
                             "Adapt _CUTS in ember_sim/deploy/firmware.py")
        return found.groups()

    (period,), timed = groups(_PERIOD, main), re.sub(_PERIOD, "kControlPeriodUs", main)
    files = {name: "\n".join("\n".join(groups(pattern, timed)) for pattern in patterns) + "\n" for name, patterns in _CUTS.items()}
    if shared := re.search(_SHARED, "".join(files.values())):
        raise BuildError(f"main.cpp of the firmware has {shared[0]!r} in the middle of its code, where all rockets of a batch would share it. Put it into g_state")

    controllers = {name: kind for kind, name in re.findall(_CONTROLLERS, main, re.MULTILINE)}
    headers = re.findall(r'^#include "control/.*"$', main, re.MULTILINE)
    if policy:
        controllers[groups(_STEERS, main)[0]] = policy.class_name
        headers.append(f'#include "{policy.stem}.h"')
    return files | {
        "main_state.inc": f"thread_local {files['main_state.inc']}",
        "main_head.h": "\n".join(["#include <cstdint>", *headers, f"constexpr uint32_t kControlPeriodUs = {period};"]) + "\n",
        "main_controllers.inc": "\n".join([*(f"thread_local ctrl::{kind} {name};" for name, kind in controllers.items()), "template <typename Visit>",
                                           "void EachController(Visit visit) {", *(f"  visit({name});" for name in controllers), "}"]) + "\n",
    }


# --- what a policy needs to steer the real one ----------------------------------------------------------


@dataclass(frozen=True)
class Edit:
    """A change to a file of the firmware."""

    line: int               # in the file as it is now, counted from 1
    old: str | None         # what is there; None for a new line, which goes below it
    new: str


def activation(folder: Path, policy: CppSource) -> list[Edit]:
    """What to change in ``main.cpp`` for an exported policy to steer, once its files lie in ``src/control``.

    That is what the comment at the top of its header says, for the main.cpp there is. Nothing is left to do if this
    class steers already.

    Raises:
        BuildError: main.cpp looks different from what this module knows.
    """
    text = (folder / "src" / "main.cpp").read_text(encoding="utf-8")
    lines = text.splitlines()

    def last(pattern: str) -> int:
        """Number of the last line with a match."""
        found = [n for n, line in enumerate(lines, start=1) if re.search(pattern, line)]
        if not found:
            raise BuildError(f"main.cpp of the firmware has been rearranged: no line of it matches {pattern!r} any more")
        return found[-1]

    if (steering := re.search(_STEERS, text)) is None:
        raise BuildError(f"main.cpp of the firmware has been rearranged: nothing in it matches {_STEERS!r} any more")
    now, known = steering[1], {name: kind for kind, name in re.findall(_CONTROLLERS, text, re.MULTILINE)}
    ours = next((name for name, kind in known.items() if kind == policy.class_name), "g_policy" if "g_policy" not in known else f"g_{policy.stem}")
    include, edits = f'#include "control/{policy.stem}.h"', []
    if include not in lines:
        edits.append(Edit(last(r'^#include "control/'), None, include))
    if ours not in known:
        edits.append(Edit(last(_CONTROLLERS), None, f"ctrl::{policy.class_name} {ours};"))
    if ours != now:
        for call in ("Reset()", "Update(ci, dt)"):
            at = last(re.escape(f"{now}.{call}"))
            edits.append(Edit(at, lines[at - 1], lines[at - 1].replace(f"{now}.{call}", f"{ours}.{call}")))
    return sorted(edits, key=lambda edit: edit.line)


class _Settings(ctypes.Structure):
    _fields_ = [("tick", ctypes.c_double), ("imu_rate", ctypes.c_double), ("baro_rate", ctypes.c_double), ("pid", ctypes.c_float * 3)]


class FirmwareController(Controller):
    """One flight computer per row of the batch.

    The inertial sensor and the barometer are what the navigation state passes on of them: rate and
    specific force are the last IMU sample, the altitude is that of the barometer. With the estimator
    'mahony' these are the simulated sensors as the real ones are wired up, with 'truth' they
    are perfect. Between two ticks of the simulator the IMU samples lie on a straight line. The
    attitude in the navigation state counts only once, to align the filter on the pad. After
    that the firmware's own filter works it out.

    The reference is ignored, because the firmware knows only straight up. A flight that starts in
    mid-air, as in training or in ``control.analysis``, finds the flight computer in BOOST.

    One thing is left to the vehicle file. The servo library of the Teensy takes whole degrees, which
    moves the nozzle in steps of a sixth of a degree behind the linkage of ``gimbal_math.h``. That is
    ``gimbal.resolution_deg``.

    The memory holds every variable of the C++ objects; ``layout`` has their places by name.
    """

    states = STATES

    def __init__(self, library: Library, *, gains: tuple[float, float, float], dt: float, imu_rate: float, baro_rate: float, channels: int = 2,
                 opens_parachute: bool = True):
        """
        Args:
            library: from :func:`load_flight_computer`.
            gains: kp, ki and kd of the PID for both axes, as CMD_PID_SET sends them.
            imu_rate, baro_rate: samples per second, Hz.
            channels: width of the plant input; everything after the nozzle stays zero.
            opens_parachute: whether its order to do so is passed on.
        """
        super().__init__()
        self.library, self.dt, self.channels, self.opens_parachute = library, dt, channels, opens_parachute
        self.tick = entry(library.functions.flight_computer_tick, _Settings(dt, imu_rate, baro_rate, gains))
        names = library.functions.flight_computer_layout().decode().split()
        self.layout: dict[str, list[int]] = {name: [] for name in names}
        for place, name in enumerate(names):
            self.layout[name].append(place)
        self.memory_size, self.numeric_memory = len(names), "policy" not in self.layout

    @classmethod
    def from_spec(cls, spec: FirmwareSpec, vehicle: "Vehicle", *, dt: float) -> "FirmwareController":
        """A policy that ``spec`` names steers as it would after its files have been added to the firmware."""
        require_gimbal(vehicle)
        avionics, folder, policy = vehicle.spec.avionics, find_firmware(spec.source), None
        if spec.policy:
            from .export import code_on_board       # which is built on this module

            policy = code_on_board(spec.policy, vehicle, folder)
        return cls(load_flight_computer(folder, policy), gains=(spec.kp, spec.ki, spec.kd), dt=dt,
                   imu_rate=avionics.imu.rate, baro_rate=avionics.barometer.rate, channels=vehicle.plant.controls.dim, opens_parachute=spec.opens_parachute)

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self.tick[0] = entry(self.library.functions.flight_computer_tick)[0]    # it lies elsewhere in every process

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        after = call_rows(self.tick, torch.cat([nav.time, ctrl_fields(nav, nav.altitude), memory], dim=-1), 2 + self.memory_size)
        return nozzle_command(after[:, :2], self.channels), after[:, 2:]

    def timeline(self, memory: Tensor, row: int = 0) -> list[tuple[str, float]]:
        """The states that one flight computer has been in and when it entered them, s since the launch command."""
        entered = memory[row, self.layout["entered"]].tolist()
        return [(name, t) for name, t in zip(STATES, entered) if t >= 0.0]

    def orders(self, memory: Tensor) -> Orders:
        """The parachute goes when ``main.cpp`` moves the servo that holds it, on entering DESCENT."""
        place, = self.layout["released"]
        released = memory[:, place:place + 1]
        return Orders(recovery=torch.where(released >= 0.0, released, NEVER)) if self.opens_parachute else Orders()


# --- does it notice the launch? ----------------------------------------------------------------------


@dataclass(frozen=True)
class LaunchCheck:
    """Whether the launch detector of the firmware fires on the nominal boost of a vehicle.

    If it does not, the flight computer stays in ARMED, where it moves neither nozzle nor parachute.
    """

    time: float | None              # s from the ignition command until it fires, None if it does not
    weakest_thrust: float | None    # smallest share of the nominal thrust with which it fires, None if 1.5 is not enough

    @property
    def problem(self) -> str | None:
        """What to tell the user if there is less than ten percent of thrust to spare."""
        if self.time is not None and self.weakest_thrust <= 0.9:
            return None
        verdict = "does not notice" if self.time is None else "only just notices"
        need = "even with half as much thrust again" if self.weakest_thrust is None else f"it takes {self.weakest_thrust:.0%} of the nominal thrust"
        return (f"The flight computer {verdict} the launch of this rocket ({need}). Without that it neither steers nor releases the parachute. "
                "See LaunchDetector in flight/detect.h of the firmware")


def check_launch(vehicle: "Vehicle", library: Library) -> LaunchCheck:
    """Let the firmware feel the nominal climb of a vehicle, nose up, with 50 to 150 percent of its thrust."""
    dt, shares = 0.01, torch.arange(0.5, 1.505, 0.01, dtype=torch.float64)[:, None]
    flight, plant = vertical_flight(vehicle, np.arange(0.0, steered_window(vehicle)[1], dt)), reference_plant(vehicle)
    with torch.no_grad():
        out = plant.evaluate(flight.time, flight.state, flight.command, flight.ctx)
    thrust = out.propulsion.thrust.sum(-1, keepdim=True) / out.mass.mass

    computer = FirmwareController(library, gains=(0.0, 0.0, 0.0), dt=dt, imu_rate=1.0 / dt, baro_rate=1.0 / dt)
    zero = shares.new_zeros(len(shares), 3)
    upright, memory = torch.nn.functional.pad(zero, (0, 1), value=1.0), computer.initial_memory(len(shares), dtype=shares.dtype)
    for time, force, push in zip(flight.time, out.specific_force_b, thrust):
        accel = force + torch.nn.functional.pad((shares - 1.0) * push, (2, 0))
        _, memory = computer(NavState(time.expand_as(shares), upright, zero, accel, zero[:, :1], zero, zero), None, memory)
    fired = memory[:, computer.layout["entered"]][:, STATES.index("BOOST")]
    enough, nominal = shares[fired >= 0.0], float(fired[(shares[:, 0] - 1.0).abs().argmin()])
    return LaunchCheck(nominal if nominal >= 0.0 else None, float(enough.min()) if len(enough) else None)


# --- does the nozzle go where it is told? -----------------------------------------------------------------

LINKAGE = Path("src", "actuators", "servos.h")
_AXES = r"^ *AxisCal cal_x_\{(.*?)\}, cal_y_\{(.*?)\};$"
_AXIS = r"^  float (?:center_deg|deg_per_deg|sign) = (-?[\d.]+)f;"     # in gimbal_math.h, what an axis has if nobody says otherwise


def linkage(gimbal: Gimbal, folder: Path) -> Edit | None:
    """What to change in :data:`LINKAGE` for the nozzle to go where it is told, None if the vehicle file says that it does.

    The servo of an axis goes to ``center + sign * angle * ratio`` for the ``angle`` that is wanted. If that takes the nozzle to
    ``zero + travel * angle``, it has to ask for ``(angle - zero) / travel``. After this change the vehicle file has to forget zero
    and travel, or they count twice. Of a polar mount the lines say nothing, so there it is None, too.

    Raises:
        BuildError: the file looks different from what this module knows.
    """
    if gimbal.mount.type == "polar" or (*gimbal.zero_deg, *gimbal.travel) == (0.0, 0.0, 1.0, 1.0):
        return None
    text, usual = (folder / LINKAGE).read_text(encoding="utf-8"), re.findall(_AXIS, (folder / LINKAGE).with_name("gimbal_math.h").read_text(encoding="utf-8"), re.MULTILINE)
    if (found := re.search(_AXES, text, re.MULTILINE)) is None or len(usual) != 3:
        raise BuildError(f"{LINKAGE.name} of the firmware has been rearranged: nothing in it matches {_AXES!r} any more")
    axes, zeros = [], (-gimbal.zero_deg[0], gimbal.zero_deg[1])     # a positive x_deg turns the thrust toward -x, see deploy/convention.py
    for given, zero, travel in zip(found.groups(), zeros, gimbal.travel):
        own = [value.strip().rstrip("f") for value in given.split(",") if value.strip()]
        center, ratio, sign = map(float, [*own, *usual[len(own):]])
        axes.append(f"{{{center - sign * zero * ratio / travel:.2f}f, {ratio / travel:.3f}f, {sign:.1f}f}}")
    indent = found[0][: -len(found[0].lstrip())]
    return Edit(text[: found.start()].count("\n") + 1, found[0], f"{indent}AxisCal cal_x_{axes[0]}, cal_y_{axes[1]};")


def mount_problem(gimbal: Gimbal, folder: Path) -> str | None:
    """Why the firmware cannot drive this kind of mount, None if it can.

    What flies here is the deflection that the firmware asks for. The two angles of a polar mount are worked out by ``sim.loop``, so
    a flight does not show that a real board would send x and y to servos that turn and tilt.
    """
    if gimbal.mount.type != "polar" or any("polar" in file.read_text(encoding="utf-8").lower() for file in sorted((folder / LINKAGE.parent).glob("*.h"))):
        return None
    return ("This firmware only knows a mount with one servo for x and one for y. On a polar mount it would turn the nozzle the wrong way. "
            "The flights here take a board that can drive it; do not fly this firmware on the real mount.")


# --- does it push back? --------------------------------------------------------------------------------

_LEAN = 3.0                 # deg
_LEANS, _STAYS = 0.3, 0.3   # s to lean that far, and to stay there until the answer counts
#: Rotations by which the nose leans toward an axis of the body.
_SIDES = {"+x": (0.0, 1.0, 0.0), "-x": (0.0, -1.0, 0.0), "+y": (-1.0, 0.0, 0.0), "-y": (1.0, 0.0, 0.0)}


@dataclass(frozen=True)
class Answer:
    """Where the flight computer sends the nozzle of a rocket that leans, and what that does to the rocket."""

    toward: str             # one of the axes of the body, "+x" for example
    lean_deg: float
    x_deg: float            # as the firmware counts them, see pid_controller.h
    y_deg: float
    turn: float             # rad/s^2 that the lean adds to itself through the nozzle; negative if the rocket is brought back


def check_steering(vehicle: "Vehicle", computer: FirmwareController) -> list[Answer]:
    """Let the nominal rocket lean to each side in the middle of its burn, and put the answer of the flight computer into
    the equations of motion.

    The readings go through all of the firmware, from the launch on, because a policy may hold the attitude it had then
    or look at the time. Of the real linkage this knows what the vehicle file says about it.
    """
    dt, plant, middle = computer.dt, reference_plant(vehicle), float(np.mean(steered_window(vehicle)))
    flight = vertical_flight(vehicle, np.arange(0.0, middle, dt))
    with torch.no_grad():
        force = plant.evaluate(flight.time, flight.state, flight.command, flight.ctx).specific_force_b
    axes = torch.tensor([(0.0, 0.0, 0.0), *_SIDES.values()], dtype=torch.float64)      # one rocket stays upright, to compare with
    lean, count = math.radians(_LEAN) * axes, len(axes)
    leans, last = round(_LEANS / dt), len(force) - 1 - round(_STAYS / dt)
    level, memory = quat_exp(torch.zeros_like(axes)), computer.initial_memory(count, dtype=axes.dtype)
    for k in range(len(force)):
        rate = lean / (leans * dt) if last - leans < k <= last else torch.zeros_like(axes)
        same = lambda v: v[k:k + 1].expand(count, -1)  # noqa: E731
        nav = NavState(same(flight.time), level, rate, same(force), same(flight.state[:, 2:3]), same(flight.state[:, S.VEL]), same(flight.state[:, S.POS]))
        nozzle, memory = computer(nav, None, memory)

    now = rows(flight, torch.full((count,), len(force) - 1))
    state, straight = now.state.clone(), torch.zeros_like(nozzle)
    state[:, S.QUAT] = quat_exp(lean)

    def turned_by(angles: Tensor) -> Tensor:
        """Angular acceleration (B, 3) with the nozzle at these ``angles``, which it has reached."""
        state[:, S.GIMBAL] = angles[:, :2]
        with torch.no_grad():
            return plant.evaluate(now.time, state, angles, now.ctx).omega_dot

    push = turned_by(nozzle) - turned_by(straight)
    turn, sent = ((push - push[:1]) * axes).sum(-1), memory[:, computer.layout["slew"]]
    return [Answer(side, _LEAN, *map(float, sent[i]), float(turn[i])) for i, side in enumerate(_SIDES, start=1)]
