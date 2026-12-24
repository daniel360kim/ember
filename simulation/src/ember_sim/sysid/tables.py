"""Flight logs as text: what altimeters, flight computers and ground stations export.

There is no common format. What the files share is a row of titles above rows of numbers. The rest
varies: the separator, comments and lines about the device before the titles, units in brackets, at the
end of the title or not at all, columns of text, two columns of one name, and two clocks side by side.

:func:`read_table` finds the numbers, :func:`guess_columns` says what they probably are. A guess is a
proposal: the Studio shows it, and ``CalibrationSpec.columns`` overrules it.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.constants import G0, P_SL
from ..core.notes import Note
from .quantities import CLOCK, QUANTITIES, NotALog

_SEPARATORS = (",", ";", "\t", " ")     # the last one stands for any white space
_LOOKED_AT = 60                         # rows from the middle of a file that tell its layout
_SHOWN = 8                              # rows of the preview

FOOT = 0.3048                           # m
_DEG = math.pi / 180.0

#: Units by the SI unit of the quantity, as they are written in titles.
UNITS: dict[str, dict[str, float]] = {
    "s": {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0, "ms": 1e-3, "msec": 1e-3, "us": 1e-6, "min": 60.0},
    "m": {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "ft": FOOT, "feet": FOOT, "foot": FOOT, "km": 1e3, "cm": 1e-2, "mm": 1e-3},
    "m/s": {"m/s": 1.0, "mps": 1.0, "ft/s": FOOT, "fps": FOOT, "km/h": 1 / 3.6, "kmh": 1 / 3.6, "kph": 1 / 3.6, "mph": 0.44704, "kt": 0.514444, "knots": 0.514444},
    "m/s^2": {"m/s2": 1.0, "m/s/s": 1.0, "g": G0, "gs": G0, "mg": 1e-3 * G0, "ft/s2": FOOT, "ft/s/s": FOOT},
    "Pa": {"pa": 1.0, "hpa": 100.0, "mbar": 100.0, "mb": 100.0, "kpa": 1e3, "bar": 1e5, "psi": 6894.757, "inhg": 3386.389},
    "rad": {"rad": 1.0, "deg": _DEG, "degrees": _DEG, "\N{DEGREE SIGN}": _DEG},
    "rad/s": {"rad/s": 1.0, "deg/s": _DEG, "dps": _DEG, "\N{DEGREE SIGN}/s": _DEG},
    "deg": {"deg": 1.0, "degrees": 1.0, "\N{DEGREE SIGN}": 1.0, "rad": 1.0 / _DEG},
    "": {},
}


# --- reading ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    titles: list[str]           # unique; the second "altitude" of a file is called "altitude (2)"
    values: np.ndarray          # (rows, columns), NaN for what is not a number
    preview: list[list[str]]    # the first rows as they are in the file

    def column(self, title: str) -> np.ndarray:
        try:
            return self.values[:, self.titles.index(title)]
        except ValueError:
            raise ValueError(f"the log has no column {title!r}; it has {', '.join(map(repr, self.titles))}") from None


def read_table(path: str | Path) -> Table:
    """The numbers in a text file with columns.

    Raises:
        NotALog: there are no rows with at least two numbers.
    """
    path = Path(path)
    lines = [line for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if line.strip()]
    rows = [k for k, line in enumerate(lines) if not line.lstrip().startswith("#")]     # OpenRocket notes events between the rows
    separator = _separator([lines[k] for k in rows])
    start = _first_data_row([lines[k] for k in rows[:2000]], separator)
    if start is None:
        raise NotALog(f"{path.name} holds no table: expected a row of column titles and below it rows of numbers, separated by commas, semicolons or tabs")
    data = [lines[k] for k in rows[start:]]
    values = _numbers(data, separator)
    head = _split(lines[rows[start] - 1], separator) if rows[start] > 0 else []         # which may look like a comment
    return Table(_titles(head, values.shape[1]), values, [_split(line, separator) for line in data[:_SHOWN]])


def _split(line: str, separator: str) -> list[str]:
    cells = line.split() if separator == " " else next(csv.reader([line], delimiter=separator))
    return [cell.strip() for cell in cells]


def _number(cell: str, separator: str) -> float:
    try:
        value = float(cell if separator == "," else cell.replace(",", "."))
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _count(line: str, separator: str) -> int:
    """How many numbers a line holds."""
    return sum(math.isfinite(_number(cell, separator)) for cell in _split(line, separator))


def _separator(lines: list[str]) -> str:
    """The one that yields the most numbers in the middle of the file, where the data is, and among equals the least of anything else."""
    middle = len(lines) // 2
    sample = lines[max(0, middle - _LOOKED_AT // 2):middle + _LOOKED_AT // 2 + 1]

    def yields(separator: str) -> tuple[int, int]:
        numbers = sum(_count(line, separator) for line in sample)
        return numbers, numbers - sum(len(_split(line, separator)) for line in sample)

    return max(_SEPARATORS, key=yields)


def _first_data_row(lines: list[str], separator: str) -> int | None:
    """The first row with two numbers from where on most rows have as many. Some may have gaps."""
    good = [_count(line, separator) >= 2 for line in lines]
    return next((i for i, first in enumerate(good) if first and sum(good[i:i + 5]) >= min(3, max(2, len(good) - i))), None)


def _numbers(lines: list[str], separator: str) -> np.ndarray:
    try:
        return np.loadtxt(lines, delimiter=None if separator == " " else separator, comments=None, ndmin=2)
    except ValueError:      # text in some cell, or a decimal comma
        rows = [[_number(cell, separator) for cell in _split(line, separator)] for line in lines]
    width = Counter(map(len, rows)).most_common(1)[0][0]
    return np.array([(row + [math.nan] * width)[:width] for row in rows])


def _titles(head: list[str], width: int) -> list[str]:
    """One distinct title per column."""
    titles: list[str] = []
    for k in range(width):
        title = (head[k] if k < len(head) else "").lstrip("# ") or f"column {k + 1}"
        name, n = title, 2
        while name in titles:
            name, n = f"{title} ({n})", n + 1
        titles.append(name)
    return titles


# --- titles -------------------------------------------------------------------------------


def _plain(unit: str) -> str:
    """A unit without the variations in which people write it."""
    unit = unit.lower().replace(" ", "").replace("\N{SUPERSCRIPT TWO}", "2").replace("^", "").replace("\N{MICRO SIGN}", "u")
    return re.sub(r"-?(agl|msl)$", "", unit)


def _is_unit(text: str) -> bool:
    return any(_plain(text) in units for units in UNITS.values())


def title_unit(title: str) -> tuple[str, str]:
    """What a column is called, as words in lower case, and the unit in its title or "": ``Axial Accel (Gs)``, ``alt_ft``."""
    words = re.sub(r"[^\w]+|_", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", title)).lower().split()
    if (bracket := re.search(r"[(\[]([^)\]]*)[)\]]\s*$", title)) and _is_unit(bracket[1]):
        name = title_unit(title[:bracket.start()] + " .")[0]
        return name + (" agl" if "agl" in bracket[1].lower() else ""), _plain(bracket[1])
    for n in (2, 1):        # v_m_s, alt_ft
        if len(words) > n and _is_unit("/".join(words[-n:])):
            return " ".join(words[:-n]), "/".join(words[-n:])
    return " ".join(words), ""


def scale_from_title(name: str, title: str) -> float | None:
    """Factor that turns a column into the SI unit of a quantity, if its title says so."""
    return UNITS[QUANTITIES["time" if name.startswith(CLOCK) else name].unit].get(title_unit(title)[1])


# --- guessing -----------------------------------------------------------------------------

_IS_CLOCK = re.compile(r"^(t|ts|time|timestamp|clock|millis|micros)\b|\btime$")
_ACCELERATION = r"acc(el(eration|erometer)?)?"

#: What titles look like. For each quantity the first pattern that fits any column counts.
_PATTERNS: tuple[tuple[str, str], ...] = (
    ("latitude", r"\blat(itude)?\b"),
    ("longitude", r"\b(lon|long|lng|longitude)\b"),
    ("position.up", r"\b(gps|gnss)\b.*\b(alt(itude)?|height)\b"),
    ("altitude", r"\bagl\b"),
    ("altitude", r"\bheight\b"),
    ("altitude", r"\balt(itude)?\b"),
    ("altitude", r"^[zh]$"),
    ("pressure", r"^(baro |air |static )?(pressure|press|p)$"),
    ("vertical_speed", r"^(vz|vertv|climb rate)$|\bvert(ical)? (speed|velocity|vel)\b"),
    ("vertical_speed", r"^(filtered |baro )?(velocity|speed|vel|v)$"),
    ("acceleration.up", rf"\bvert(ical)? {_ACCELERATION}\b"),
    ("specific_force.z", rf"\baxial {_ACCELERATION}\b"),
    ("specific_force.z", rf"^(filtered )?{_ACCELERATION}$"),
    ("tilt", r"\btilt\b"),
    ("omega.z", r"\broll rate\b"),
)
_ACCELEROMETER_AXIS = re.compile(rf"^(a|{_ACCELERATION} ?)([xyz])$")
_FROM_SATELLITES = re.compile(r"\b(sat\w*|nsat|horzv|hdop|pdop|fix)\b")


@dataclass
class Guess:
    columns: dict[str, str] = field(default_factory=dict)       # quantity to title, as in CalibrationSpec.columns
    scales: dict[str, float] = field(default_factory=dict)      # quantity to factor, those that are not 1
    notes: list[Note] = field(default_factory=list)             # what was assumed without a hint in the file


def guess_columns(table: Table) -> Guess:
    """What the columns of a log probably mean, from their titles and, where these are silent, from their values."""
    names = [title_unit(title)[0] for title in table.titles]
    clocks = [k for k, name in enumerate(names) if _IS_CLOCK.search(name) and _advances(table.values[:, k])]
    found = _match(table, {k: name for k, name in enumerate(names) if k not in clocks})
    in_feet = _is_in_feet(table, found)
    if "altitude" in found:     # these say the same once more, worked out from the same sensor
        found = {name: place for name, place in found.items() if name not in ("pressure", "vertical_speed")}
    guess = Guess()
    if not found:
        guess.notes.append(Note("titles", "no column has a title that says what it is"))
        return guess
    if not clocks:
        guess.notes.append(Note("clock", "no column looks like a clock"))
        return guess
    clock_of = {name: max((c for c in clocks if c < k), default=clocks[0]) for name, (k, _) in found.items()}
    main = clock_of.get("altitude", next(iter(clock_of.values())))
    chosen = {"time": (main, 1.0), **{f"{CLOCK}{name}": (c, 1.0) for name, c in clock_of.items() if c != main}, **found}
    for name, (k, sign) in chosen.items():
        guess.columns[name] = table.titles[k]
        if name == "altitude" and in_feet:
            guess.notes.append(Note("unit", f"{table.titles[k]!r} has no unit; next to the pressure in the same table it must be in feet"))
            scale = FOOT
        else:
            scale = sign * _scale(name, table, k, guess.notes)
        if scale != 1.0:
            guess.scales[name] = scale
    return guess


def _is_in_feet(table: Table, found: dict[str, tuple[int, float]]) -> bool:
    """Whether an altitude without a unit grows three times faster than the pressure in the same table lets a height in metres grow."""
    if not {"altitude", "pressure"} <= found.keys() or title_unit(table.titles[found["altitude"][0]])[1]:
        return False
    altitude, pressure = (table.values[:, found[name][0]] for name in ("altitude", "pressure"))
    pascal = pressure * _scale("pressure", table, found["pressure"][0], [])
    with np.errstate(invalid="ignore", divide="ignore"):
        height = 44330.0 * (1.0 - (pascal / P_SL) ** 0.1903)
    return 2.5 < np.nanmax(altitude - altitude[0]) / max(np.nanmax(height - height[0]), 1.0) < 4.0


def _advances(values: np.ndarray) -> bool:
    """Whether a column can be a clock. A temperature called T cannot. Some rows may be out of order."""
    steps = np.diff(values[np.isfinite(values)])
    return len(steps) > 0 and steps.max() > 0 and np.mean(steps >= 0) > 0.9


def _match(table: Table, names: dict[int, str]) -> dict[str, tuple[int, float]]:
    """Quantity to column and sign."""
    found: dict[str, tuple[int, float]] = {}
    for quantity, pattern in _PATTERNS:
        fitting = [k for k, name in names.items() if re.search(pattern, name) and k not in {c for c, _ in found.values()}]
        if fitting and quantity not in found:
            units = {k: scale_from_title(quantity, table.titles[k]) for k in fitting}
            found[quantity] = min(fitting, key=lambda k: (units[k] != 1.0, units[k] is None, k)), 1.0
    altitudes = [k for k, name in names.items() if re.search(r"\b(alt(itude)?|height)\b", name)]
    if "longitude" in found and "position.up" not in found:     # a receiver lists its altitude behind the position
        behind = [k for k in altitudes if k > found["longitude"][0]]
        only_receiver = "pressure" not in found and any(map(_FROM_SATELLITES.search, names.values()))
        if only_receiver and "altitude" in found:
            found["position.up"] = found.pop("altitude")
        elif behind and found.get("altitude", (-1,))[0] not in behind:
            found["position.up"] = behind[0], 1.0
    axes = [k for k, name in names.items() if _ACCELEROMETER_AXIS.search(name)]
    if "specific_force.z" not in found and len(axes) == 3:
        rest = np.nanmedian(table.values[:20, axes], axis=0)
        along = int(np.argmax(np.abs(rest)))
        if abs(rest[along]) > 0.8 * np.linalg.norm(rest):       # gravity shows which axis points up on the pad
            found["specific_force.z"] = axes[along], float(np.sign(rest[along]))
    return found


def _scale(name: str, table: Table, k: int, notes: list[Note]) -> float:
    title, values = table.titles[k], table.values[:, k]
    if (known := scale_from_title(name, title)) is not None:
        return known
    unit = _usual_unit("time" if name.startswith(CLOCK) else name, values[np.isfinite(values)])
    if unit is None:
        return 1.0
    dimension = QUANTITIES["time" if name.startswith(CLOCK) else name].unit
    notes.append(Note("unit", f"{title!r} has no unit and is taken to be in {unit}"))
    return UNITS[dimension][_plain(unit)]


def _usual_unit(name: str, values: np.ndarray) -> str | None:
    """The unit in which numbers of this size are usual, None to take them as SI without a remark."""
    if len(values) < 2:
        return None
    match name:
        case "time":
            duration, step = float(np.ptp(values)), float(np.median(np.abs(np.diff(values))))
            if duration < 5e3 or bool((values != np.round(values)).any()):      # seconds, which usually have decimals
                return None
            return "us" if step >= 500.0 and duration > 7.2e6 else "ms"         # hours of ms with two samples per second are unlikely
        case "pressure":
            typical = float(np.median(values))
            return "Pa" if typical > 2e4 else "hPa" if typical > 150.0 else "kPa"
        case "specific_force.z":
            rest = abs(float(np.median(values[:5])))
            return next((unit for unit, one in (("g", 1.0), ("mg", 1e3)) if abs(rest / one - 1.0) < 0.15), None)
        case "altitude" | "position.up":
            return "m"
        case "tilt":
            return "deg"
    return None
