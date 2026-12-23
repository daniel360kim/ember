"""Readers for motor files: RASP ``.eng``, RockSim ``.rse`` and ``.csv``.

RASP and RockSim files say nothing about the grain, so its shape is estimated
(:func:`~ember_sim.propulsion.data.estimate_envelope`). A ``.csv`` can say everything::

    # name: F15
    # propellant_mass: 0.060
    # total_mass: 0.103
    time_s,thrust_N
    0.0,0.0

Its ``# key: value`` lines take the fields of the ``ThrustCurve`` specification in SI units,
plus ``exit_diameter`` for the nozzle exit.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from ..spec.vehicle import ThrustCurve
from .data import MotorData, clean_curve, estimate_envelope, motor_from_curve, motor_from_spec


def load_motor_file(path: str | Path) -> list[MotorData]:
    """Every motor in a file; the suffix decides the format.

    Entries that cannot be used are skipped with a warning, so that one typo does not hide a
    whole catalogue. A file without any usable motor raises ``ValueError``.
    """
    path = Path(path)
    parse = MOTOR_FORMATS.get(path.suffix.lower())
    if parse is None:
        raise ValueError(f"{path.name}: unknown motor file type, expected one of {', '.join(MOTOR_FORMATS)}")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return parse(text, path.name)


def _number(text: str | None) -> float | None:
    try:
        value = float(text or "")
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def _point(fields: list[str]) -> tuple[float, float] | None:
    """The leading time and thrust of a line, or None."""
    numbers = [_number(f) for f in fields[:2]]
    return None if len(numbers) < 2 or None in numbers else (numbers[0], numbers[1])


def _checked(motors: list[MotorData], problems: list[str], source: str) -> list[MotorData]:
    if not motors:
        raise ValueError(f"{source}: {'; '.join(problems) or 'the file contains no motor'}")
    for problem in problems:
        warnings.warn(f"{source}: skipped {problem}", stacklevel=4)
    return motors


# --- RASP -------------------------------------------------------------------------------


@dataclass
class _EngEntry:
    header: list[str]
    comments: list[str]
    curve: list[tuple[float, float]] = field(default_factory=list)
    problem: str = ""


def parse_eng(text: str, source: str = "eng text") -> list[MotorData]:
    """RASP format: ``;`` comments, a header line, then one time and thrust per line.

    A file may hold any number of motors, with or without comments between them. A comment
    belongs to the header that follows it. Text after a curve has returned to zero is ignored.
    """
    motors, problems = [], []
    for entry in _eng_entries(text, source):
        try:
            motors.append(_eng_motor(entry, source))
        except ValueError as error:
            problems.append(f"{entry.header[0]}: {error}")
    return _checked(motors, problems, source)


def _eng_entries(text: str, source: str) -> list[_EngEntry]:
    entries: list[_EngEntry] = []
    comments: list[str] = []
    for number, line in enumerate(text.splitlines(), 1):
        data, _, comment = line.partition(";")
        fields = data.split()
        if comment.strip():
            comments.append(comment.strip())
        if not fields:
            continue
        if len(fields) >= 6 and all(_number(fields[i]) is not None for i in (1, 2, 4, 5)):
            entries.append(_EngEntry(fields, comments))
            comments = []
            continue
        if not entries:
            raise ValueError(
                f"{source}, line {number}: expected a motor header (name, diameter mm, length mm, delays, "
                f"propellant kg, total kg, maker) but found {data.strip()!r}"
            )
        entry, point = entries[-1], _point(fields)
        ended = len(entry.curve) > 1 and entry.curve[-1][1] == 0
        if point is not None and not (ended and point[0] <= entry.curve[-1][0]):
            entry.curve.append(point)
        elif not ended:
            entry.problem = entry.problem or f"line {number} should be a time and a thrust but is {data.strip()!r}"
    return entries


def _eng_motor(entry: _EngEntry, source: str) -> MotorData:
    if entry.problem:
        raise ValueError(entry.problem)
    name, diameter, length, delays, propellant, total, *maker = entry.header
    if len(entry.curve) < 2:
        raise ValueError("the thrust curve has fewer than two points")
    time, thrust = zip(*entry.curve)
    return motor_from_curve(
        name, " ".join(maker), time, thrust, propellant_mass=float(propellant), total_mass=float(total),
        diameter=float(diameter) / 1e3, length=float(length) / 1e3, delays=delays, source=source,
        comment="\n".join(entry.comments),
    )


# --- RockSim ------------------------------------------------------------------------------


def parse_rse(text: str, source: str = "rse text") -> list[MotorData]:
    """RockSim XML: millimetres and grams, one ``eng-data`` element per sample.

    The mass and CG columns are used only where the file marks them as entered rather than
    calculated (``auto-calc-mass="0"``, ``auto-calc-cg="0"``); calculated columns hold nothing
    beyond the thrust curve. CG is that of the whole motor, measured from its front end.
    """
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError(f"{source}: document type and entity declarations are not accepted in motor files")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        raise ValueError(f"{source}: not valid XML: {error}") from None
    motors, problems = [], []
    for engine in root.iter("engine"):
        try:
            motors.append(_rse_motor(engine, source))
        except ValueError as error:
            problems.append(f"{engine.get('code', 'unnamed motor')}: {error}")
    return _checked(motors, problems, source)


def _rse_motor(engine: ElementTree.Element, source: str) -> MotorData:
    def milli(name: str) -> float:
        value = _number(engine.get(name))
        if value is None:
            raise ValueError(f"attribute {name!r} is missing or not a number")
        return value / 1e3

    samples = [[_number(point.get(key)) for key in ("t", "f", "m", "cg")] for point in engine.iter("eng-data")]
    table = np.array(samples, float).reshape(-1, 4)  # None becomes nan
    time, thrust, mass, cg = table[np.argsort(table[:, 0], kind="stable")].T
    diameter, length, propellant, total = milli("dia"), milli("len"), milli("propWt"), milli("initWt")
    if len(time) < 2 or np.isnan(time).any() or np.isnan(thrust).any():
        raise ValueError("every eng-data element needs a time 't' and a thrust 'f', and there must be at least two")
    envelope = estimate_envelope(propellant, trapezoid(thrust, time), diameter, length)
    motor = motor_from_curve(
        engine.get("code", "unnamed"), engine.get("mfg", ""), time, thrust, propellant_mass=propellant, total_mass=total,
        diameter=diameter, length=length, envelope=envelope, exit_diameter=(_number(engine.get("exitDia")) or 0.0) / 1e3,
        delays=engine.get("delays", ""), source=source, comment=(engine.findtext("comments") or "").strip(),
    )
    if engine.get("auto-calc-mass") == "0" and not np.isnan(mass).any():
        left, flow = _entered_mass(motor, time, mass / 1e3)
        z, inertia = envelope.mass_properties(left)
        motor = replace(motor, prop_mass=left, mass_flow=flow, prop_cg=z, prop_inertia=inertia)
    if engine.get("auto-calc-cg") == "0" and not np.isnan(cg).any():
        case_cg, z = _entered_cg(motor, time, cg / 1e3)
        motor = replace(motor, case_cg=case_cg, prop_cg=z)
    return motor


def _entered_mass(motor: MotorData, time: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propellant mass and its rate of loss at the motor's samples, from a file's mass column.

    RockSim writes propellant mass; some editors write the mass of the whole motor, which
    shows in the first value.
    """
    if abs(mass[0] - motor.total_mass) < abs(mass[0] - motor.propellant_mass):
        mass = mass - motor.case_mass
    time, first = np.unique(time, return_index=True)
    curve = PchipInterpolator(time, np.minimum.accumulate(np.maximum(mass[first], 0.0)))
    at = np.clip(motor.time, time[0], time[-1])
    left = np.minimum.accumulate(np.maximum(curve(at), 0.0))  # evaluation rounds
    return left, np.maximum(-curve.derivative()(at), 0.0)


def _entered_cg(motor: MotorData, time: np.ndarray, from_front: np.ndarray) -> tuple[float, np.ndarray]:
    """Case CG and propellant CG (N,) that reproduce the entered CG of the whole motor.

    The spent motor is only its case, which fixes the case CG. The last 5 percent of the
    propellant keeps its CG, because dividing by a vanishing mass would amplify rounding.
    """
    whole = motor.length - np.interp(motor.time, time, from_front)
    left = motor.prop_mass
    case_cg = float(whole[-1]) if left[-1] < 0.05 * left[0] else 0.5 * motor.length
    solid = np.flatnonzero(left > 0.05 * left[0])
    z = case_cg + (motor.case_mass + left[solid]) * (whole[solid] - case_cg) / left[solid]
    return case_cg, np.clip(np.append(z, np.full(len(left) - len(solid), z[-1])), 0.0, motor.length)


# --- CSV ----------------------------------------------------------------------------------

_CSV_KEYS = (ThrustCurve.model_fields.keys() - {"kind", "time", "thrust"}) | {"exit_diameter"}
_CSV_REQUIRED = [name for name, info in ThrustCurve.model_fields.items() if info.is_required() and name in _CSV_KEYS]


def parse_csv(text: str, source: str = "csv text") -> list[MotorData]:
    """Two columns, seconds and newtons, after ``# key: value`` lines describing the motor."""
    about: dict[str, str] = {}
    comments, points = [], []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        entry = re.fullmatch(r"#\s*(\w+)\s*:\s*(.+)", line)
        if entry and entry[1] in _CSV_KEYS:
            about[entry[1]] = entry[2]
        elif line.startswith("#"):
            comments.append(line.lstrip("# "))
        elif line:
            point = _point(re.split(r"[,;\s]+", line))
            if point is not None:
                points.append(point)
            elif points:
                raise ValueError(f"{source}, line {number}: expected a time and a thrust but found {line!r}")
    missing = [name for name in _CSV_REQUIRED if name not in about]
    if missing:
        raise ValueError(f"{source}: a .csv needs lines such as '# propellant_mass: 0.060' (SI units) for {', '.join(missing)}")
    if len(points) < 2:
        raise ValueError(f"{source}: the thrust curve has fewer than two points")
    exit_text = about.pop("exit_diameter", None)
    exit_diameter = _number(exit_text)
    if exit_text and not exit_diameter:
        raise ValueError(f"{source}: exit_diameter must be a number in metres, not {exit_text!r}")
    time, thrust = clean_curve(*zip(*points))
    spec = ThrustCurve.model_validate({"name": Path(source).stem, **about, "time": time.tolist(), "thrust": thrust.tolist()})
    return [motor_from_spec(spec, exit_diameter, source=source, comment="\n".join(c for c in comments if c))]


#: Reader for each file suffix.
MOTOR_FORMATS: dict[str, Callable[[str, str], list[MotorData]]] = {".eng": parse_eng, ".rse": parse_rse, ".csv": parse_csv}
