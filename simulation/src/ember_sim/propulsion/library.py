"""Motors by name, and the one entry point that turns any motor reference into data."""

from __future__ import annotations

import difflib
import itertools
import os
import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from ..spec.vehicle import GrainMotor, MotorFile, MotorRef, ThrustCurve
from .ballistics import simulate_grain_motor
from .data import MotorData, motor_from_spec
from .files import MOTOR_FORMATS, load_motor_file
from .naming import FILLER, MANUFACTURERS, common_name, manufacturer_name, words
from .thrustcurve import default_cache_dir

BUNDLED_MOTORS = Path(__file__).parent / "motors"
#: Environment variable listing further directories, separated like PATH.
MOTOR_PATH_VARIABLE = "EMBER_MOTOR_PATH"

_DELAY = re.compile(r"[- ](p|\d{1,2}[a-z]?)$")


class MotorLookupError(LookupError):
    """No motor, or more than one, goes by the requested name."""


class MotorLibrary:
    """The bundled motors plus those in user directories.

    Args:
        directories: searched recursively for ``.eng``, ``.rse`` and ``.csv`` files. Earlier
            directories win over later ones, and all of them over the bundle, when two files
            describe the same motor.
        bundled: include the motors that ship with Ember.
    """

    def __init__(self, directories: Iterable[str | Path] = (), *, bundled: bool = True):
        self.directories = tuple(Path(d) for d in directories) + ((BUNDLED_MOTORS,) if bundled else ())
        self._shelves = [_read_directory(d) for d in self.directories]
        by_name: dict[tuple[str, str], MotorData] = {}
        for motor in itertools.chain(*self._shelves):
            by_name.setdefault((motor.manufacturer.lower(), motor.designation.lower()), motor)
        self.motors: tuple[MotorData, ...] = tuple(sorted(by_name.values(), key=lambda m: m.total_impulse))

    @classmethod
    def default(cls) -> "MotorLibrary":
        """Bundle, directories in ``EMBER_MOTOR_PATH`` and everything downloaded from ThrustCurve.org."""
        listed = [Path(d).expanduser() for d in os.environ.get(MOTOR_PATH_VARIABLE, "").split(os.pathsep) if d]
        downloads = default_cache_dir()
        return cls([*listed, downloads] if downloads.is_dir() else listed)

    def find(self, name: str) -> MotorData:
        """The motor called ``name``: 'Estes F15', 'F15', 'F15-4', 'CTI M1670', 'M1670-BS', ..."""
        return find_motor(name, *self._shelves)

    def search(self, text: str = "", *, manufacturer: str | None = None, impulse_class: str | None = None,
               diameter: float | None = None) -> list[MotorData]:
        """Motors matching every given criterion, smallest impulse first.

        Args:
            text: parts of the maker's name or the designation, in any order.
            manufacturer: name or abbreviation.
            impulse_class: letter, e.g. ``"M"``.
            diameter: m; motors within 1.5 mm count, so 75 and 76 mm hardware match.
        """
        maker = manufacturer_name(manufacturer) if manufacturer else None
        return [
            m for m in self.motors
            if all(part in m.name.lower() for part in text.lower().split())
            and (maker is None or m.manufacturer == maker)
            and (impulse_class is None or m.impulse_class == impulse_class.upper())
            and (diameter is None or abs(m.diameter - diameter) <= 1.5e-3)
        ]


def find_motor(name: str, *shelves: Sequence[MotorData]) -> MotorData:
    """The one motor meant by a loosely written name; raises :class:`MotorLookupError`.

    Shelves are tried in order and the first with a match decides, so a user's motor is not made
    ambiguous by a similar one in the bundle. Every word has to fit: a motor that differs only in
    its propellant letter ('K1000W' for 'K1000T') is suggested, never substituted.
    """
    for shelf in shelves:
        matches = _matches(name, shelf)
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise MotorLookupError(f"{name!r} could be any of {_listing(matches)}; add the maker or the full designation")
    near = _similar(name, list(itertools.chain(*shelves)))
    hint = f"close matches are {_listing(near)}" if near else "nothing similar is available"
    raise MotorLookupError(
        f"no motor named {name!r}; {hint}. To add one, put its .eng, .rse or .csv file in a directory listed in "
        f"{MOTOR_PATH_VARIABLE}, or point to it with {{kind: file, path: ...}}"
    )


def _matches(name: str, motors: Sequence[MotorData]) -> list[MotorData]:
    """Best candidates. Of several entries for the same motor only the first counts."""
    wanted = {w for w in words(name) if w not in FILLER}
    found = _named(wanted, motors)
    if not found and (delay := _DELAY.search(name.lower())):
        wanted -= {delay[1]}  # 'F15-4' names an F15 and its ejection delay
        found = _named(wanted, motors)
    best = [m for m in found if wanted >= set(words(m.designation))] or found
    distinct: dict[str, MotorData] = {}
    for m in best:
        distinct.setdefault(m.name.lower(), m)
    return list(distinct.values())


def _named(wanted: set[str], motors: Sequence[MotorData]) -> list[MotorData]:
    """Motors whose designation and maker account for every word, at least one by designation."""
    matches = []
    for m in motors:
        model = {*words(m.designation), m.common_name.lower()}
        maker = {*words(m.manufacturer), *MANUFACTURERS.get(m.manufacturer, ())}
        if wanted & model and wanted <= model | maker:
            matches.append(m)
    return matches


def _similar(name: str, motors: Sequence[MotorData], count: int = 5) -> list[MotorData]:
    same_class_and_thrust = [m for m in motors if m.common_name == common_name(name)]
    forms = {form.lower(): m for m in motors for form in (m.common_name, f"{m.manufacturer} {m.common_name}")}
    spelled_alike = [forms[form] for form in difflib.get_close_matches(name.lower(), forms, n=count, cutoff=0.6)]
    return (same_class_and_thrust + spelled_alike)[:count]


def _listing(motors: Iterable[MotorData]) -> str:
    return ", ".join(dict.fromkeys(m.name for m in motors))


def _read_directory(directory: Path) -> list[MotorData]:
    motors = []
    if not directory.is_dir():
        raise NotADirectoryError(f"motor directory {directory} does not exist")
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() in MOTOR_FORMATS and path.is_file():
            state = path.stat()
            try:
                motors += _load_unchanged(path, state.st_mtime_ns, state.st_size)
            except ValueError as error:
                warnings.warn(f"motor library: {error}", stacklevel=2)
    return motors


@lru_cache(maxsize=None)
def _load_unchanged(path: Path, modified_ns: int, size: int) -> list[MotorData]:
    """Every motor reference opens the library, so a file is parsed again only when it changes."""
    return load_motor_file(path)


def resolve_motor(ref: MotorRef, base_dir: Path | None = None, library: MotorLibrary | None = None) -> MotorData:
    """Motor data for any kind of reference a vehicle file can hold.

    Args:
        ref: library name, ``ThrustCurve``, ``GrainMotor`` or ``MotorFile``.
        base_dir: directory of the vehicle file, for relative paths.
        library: defaults to :meth:`MotorLibrary.default`.
    """
    if isinstance(ref, ThrustCurve):
        return motor_from_spec(ref)
    if isinstance(ref, GrainMotor):
        return simulate_grain_motor(ref)[0]
    library = library or MotorLibrary.default()
    if isinstance(ref, MotorFile):
        return _from_file(ref, base_dir, library)
    return library.find(ref)


def _from_file(ref: MotorFile, base_dir: Path | None, library: MotorLibrary) -> MotorData:
    folders = [Path(base_dir) if base_dir else Path.cwd(), *library.directories]
    path = next((folder / ref.path for folder in folders if (folder / ref.path).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"motor file {ref.path!r} is not in {', '.join(str(f) for f in folders)}")
    motors = load_motor_file(path)
    if ref.designation:
        return find_motor(ref.designation, motors)
    if len(motors) > 1:
        raise MotorLookupError(f"{path.name} holds {len(motors)} motors; set 'designation' to one of {_listing(motors)}")
    return motors[0]
