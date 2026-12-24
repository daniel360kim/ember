"""Read OpenRocket designs (``.ork``) as Ember vehicles.

    spec = load_ork("rocket.ork")                            # the flight configuration selected in the file
    spec = load_ork("rocket.ork", configuration="[C6-5]")    # another one
    spec.metadata["import_warnings"]                         # what could not be carried over exactly

The file is XML, usually inside a zip. Its x axis points aft from the nose tip and its roll
angles run from +y toward +z, so Ember's body axes are ``(x, y) = (y, -z)`` of the file and
roll positions change sign.

Whatever has an exact counterpart becomes that counterpart. The rest keeps at least its mass,
position and thrust:

  * tubes and rings off the centreline, such as motor clusters, become mass parts,
  * shoulder caps, shoulders of transitions, fin tabs and fillets become separate parts,
  * a pod becomes one mass part plus its motors and recovery devices,
  * tube fins become mass parts,
  * strap-on boosters are left out.

Every compromise that changes the flight adds a sentence to ``metadata["import_warnings"]``.
Colours and names survive; decals and stored simulation results do not.
"""

from __future__ import annotations

import gzip
import math
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterator, NoReturn
from xml.parsers import expat

import numpy as np
from pydantic import ValidationError

from ..core.constants import G0
from ..geometry.build import build_geometry
from ..geometry.model import MassItem, combine_mass
from ..geometry.shapes import nose_profile, transition_profile
from ..spec.materials import MATERIALS, Finish, MaterialRef, MaterialSpec
from ..spec.vehicle import (
    LEAST_EXPONENT, BodyComponent, BodyTube, Bulkhead, FinSet, Ignition, InnerTube, LaunchLug, MassPart, MeasuredMass, MotorMount, MotorRef, NoseCone,
    NoseShape, Parachute, Part, Placement, Protuberance, RailButtons, RecoveryTrigger, Stage, Streamer, ThrustCurve, Transition, VehicleSpec,
)

# The file may come from anywhere. No real design is near these limits: OpenRocket's own examples
# unpack to 3 MB at most, with 1200 elements and attributes besides stored simulations, and tags of 1 kB.
MAX_BYTES = 100_000_000
MAX_MARKUP = 100_000      # elements and attributes, of the design and its motors together
MAX_TAG = 1_000_000       # bytes
MAX_DEPTH = 100
MAX_COPIES = 100          # of one component
MAX_PARTS = 5_000         # in the imported vehicle
MAX_NUMBER = 1e6          # for any length, mass, density or altitude, in SI units

THIN = 1e-7               # m, stands in for a wall of zero thickness, which the schema does not allow
POINT = 1e-4              # m, stands in for the end of a pointed tail and for a tube without length
CENTRED = 1e-6            # m, lateral offset below which a part counts as coaxial
WEIGHTLESS = 1e-3         # kg/m^3, stands in for a material without density, for the same reason
DEFAULT_RADIUS = 0.025    # m, OpenRocket's, for an automatic radius with nothing to copy
DEFAULT_WALL = 0.002      # m, OpenRocket's, for body components

BODY_TAGS = ("nosecone", "bodytube", "transition")
BOOSTER_TAGS = ("parallelstage", "boosterset")   # strap-ons, by their present and former name
SHAPES: dict[str, NoseShape] = {"conical": "conical", "ogive": "ogive", "ellipsoid": "elliptical", "power": "power", "parabolic": "parabolic", "haack": "haack"}
FINISHES: dict[str, Finish] = {
    "mirror": "mirror", "polished": "polished", "optimum": "optimum_paint", "smooth": "smooth_paint", "normal": "regular_paint",
    "unfinished": "unfinished", "rough": "rough", "finishpolished": "polished", "roughunfinished": "printed_fdm",
}
INEXACT_FINISHES = {"finishpolished": "0.5 um roughness as 2 um", "roughunfinished": "250 um roughness as 200 um"}
MASS_KINDS = {
    "altimeter": "avionics", "flightcomputer": "avionics", "tracker": "avionics", "battery": "battery", "payload": "payload",
    "deploymentcharge": "recovery", "recoveryhardware": "recovery",
}
# Words in a material name that identify one of ours. OpenRocket stores density but not
# Young's modulus, so the stiffness comes from here. First match wins.
MATERIAL_WORDS = {
    "phenolic": "kraft_phenolic", "blue ?tube": "blue_tube", "quantum": "quantum_tube", "cardboard": "cardboard", "paper": "cardboard",
    "kraft": "cardboard", "fib(er|re)glass": "fiberglass", "g1[02]": "fiberglass", "carbon": "carbon_fiber", "aircraft": "plywood_aircraft",
    "plywood": "plywood_birch", "birch": "plywood_birch", "basswood": "basswood", "balsa": "balsa", "pla": "pla", "petg": "petg", "abs": "abs",
    "asa": "asa", "nylon": "nylon", "polystyrene": "polystyrene", "polycarbonate": "polycarbonate", "acrylic": "acrylic", "depron": "depron",
    "alumini?um": "aluminum_6061", "steel": "steel", "brass": "brass", "titanium": "titanium", "lead": "lead",
}


class OrkError(ValueError):
    """The file cannot be read as an OpenRocket design; the message says why."""


def load_ork(path: str | Path, configuration: str | None = None) -> VehicleSpec:
    """Vehicle described by an ``.ork`` file, in one of its flight configurations.

    Args:
        configuration: name or id of the flight configuration whose motors, delays and stages
            to use. None takes the one selected in the file; ``metadata["configurations"]`` of
            the result lists them all.

    Motors keep the thrust curve embedded in the file when there is one. Otherwise the mount
    refers to the motor library by name, for example ``"Estes C6"``, and
    ``metadata["motors"]`` holds what the file says about it.
    """
    path = Path(path)
    try:
        with closing(_Archive(path)) as archive:
            return _Importer(archive, configuration).vehicle()
    except OrkError:
        raise
    except ValueError as e:  # from the schema or from the geometry
        raise OrkError(f"{path.name} describes a rocket that cannot be built: {_problem(e)}") from e


# --- reading the file ---------------------------------------------------------------------


@contextmanager
def _unpacking(name: str) -> Iterator[None]:
    """Explains whatever the standard library raises on a damaged archive."""
    try:
        yield
    except (OSError, EOFError, RuntimeError, ValueError, zlib.error, zipfile.BadZipFile) as e:
        raise OrkError(f"{name} cannot be unpacked: {e}") from e


class _Archive:
    """The design and its attachments: a zip, a gzip stream or bare XML. The content is untrusted."""

    def __init__(self, path: Path):
        self.path = path
        self._markup = 0        # elements and attributes so far
        self._zip: zipfile.ZipFile | None = None
        self._members: dict[str, zipfile.ZipInfo] = {}
        with path.open("rb") as f:
            start = f.read(2)
        self._gzipped = start == b"\x1f\x8b"
        if start == b"PK":
            with _unpacking(path.name):
                self._zip = zipfile.ZipFile(path)
            self._members = {i.filename: i for i in self._zip.infolist() if i.filename.lower().endswith((".ork", ".rse"))}
            self._check_size(sum(i.file_size for i in self._members.values()))

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    def design(self) -> ET.Element:
        root = self._parse(self._design_xml(), self.path.name)
        if root.tag != "openrocket" or root.find("rocket") is None:
            found = "it holds no rocket" if root.tag == "openrocket" else f"its root element is <{root.tag}>"
            raise OrkError(f"{self.path.name} is not an OpenRocket design: {found}")
        return root

    def thrust_curve(self, digest: str) -> ThrustCurve | None:
        """The motor OpenRocket embedded under this digest, if any."""
        name = f"thrustcurves/{digest}.rse"
        return _thrust_curve(self._parse(self._member(name), name)) if name in self._members else None

    def _design_xml(self) -> bytes:
        if self._zip is not None:
            name = next((n for n in self._members if n.lower().endswith(".ork")), None)
            if name is None:
                raise OrkError(f"{self.path.name} is a zip file without an .ork design inside")
            return self._member(name)
        with _unpacking(self.path.name), gzip.open(self.path) if self._gzipped else self.path.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
        self._check_size(len(data))
        return data

    def _member(self, name: str) -> bytes:
        info = self._members[name]
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise OrkError(f"{name} is compressed in a way that OpenRocket does not use")
        with _unpacking(name), self._zip.open(info) as f:
            return f.read(info.file_size)  # without a size, all of it would be unpacked and then cut to what it claims to be

    def _check_size(self, size: int) -> None:
        if size > MAX_BYTES:
            raise OrkError(f"{self.path.name} unpacks to more than {MAX_BYTES // 10**6} MB; refusing to read it")

    def _parse(self, data: bytes, name: str) -> ET.Element:
        """Element tree of untrusted XML. Stored simulations, most of a typical file, are left empty.

        Document types are refused, which rules out entity expansion and external entities.
        """
        builder, parser = ET.TreeBuilder(), expat.ParserCreate()
        depth = 0
        simulation: int | None = None  # depth of the one being skipped

        def refuse(*_) -> NoReturn:
            raise OrkError(f"{name} declares a document type, which OpenRocket never writes; refusing to read it")

        def start(tag: str, attributes: dict[str, str]) -> None:
            nonlocal depth, simulation
            depth += 1
            if simulation is None:
                self._markup += 1 + len(attributes)
                if self._markup > MAX_MARKUP or depth > MAX_DEPTH:
                    raise too_much
                builder.start(tag, attributes)
                if tag == "simulation":
                    simulation = depth

        def end(tag: str) -> None:
            nonlocal depth, simulation
            if simulation in (None, depth):
                builder.end(tag)
                simulation = None
            depth -= 1

        def text(content: str) -> None:
            if simulation is None:
                builder.data(content)

        too_much = OrkError(f"{name} has more elements or deeper nesting than any real design; refusing to read it")
        parser.buffer_text = True
        parser.StartDoctypeDeclHandler, parser.StartElementHandler = refuse, start
        parser.EndElementHandler, parser.CharacterDataHandler = end, text
        try:
            for fed in range(0, len(data), MAX_TAG):
                if fed - parser.CurrentByteIndex > MAX_TAG:     # it still waits for the end of what began there
                    raise too_much
                parser.Parse(data[fed:fed + MAX_TAG])
            parser.Parse(b"", True)
        except OrkError:
            raise
        except (expat.ExpatError, LookupError, ValueError) as e:  # the last two for encodings that Python cannot read
            raise OrkError(f"{name} is not valid XML: {e}") from e
        return builder.close()


def _thrust_curve(rse: ET.Element) -> ThrustCurve:
    """The first motor of a RockSim engine file (millimetres, grams, newtons, seconds)."""
    engine = rse.find(".//engine")
    if engine is None:
        raise OrkError("it holds no motor")
    diameter, length, loaded, propellant = (round(_quantity(engine, k) * 1e-3, 9) for k in ("dia", "len", "initWt", "propWt"))
    curve = {0.0: 0.0} | {_quantity(p, "t"): _quantity(p, "f") for p in engine.iter("eng-data")}
    impulse = float(np.trapezoid(list(curve.values()), list(curve)))
    # In OpenRocket's motor database black powder, which burns from the nozzle end, delivers 30 to
    # 90 s of specific impulse, and nearly everything else more than 120 s.
    burn = "end" if impulse < 120.0 * G0 * propellant else "core"
    return ThrustCurve(name=engine.get("code", ""), manufacturer=engine.get("mfg", ""), time=list(curve), thrust=list(curve.values()), propellant_mass=propellant,
                       total_mass=loaded, diameter=diameter, length=length, **{"burn": burn, **_balance(engine, loaded, propellant, length)})


def _balance(engine: ET.Element, loaded: float, propellant: float, length: float) -> dict[str, Any]:
    """Where case and grain have their centres and how the grain burns, if the motor does not balance in its middle.

    The file has mass and CG of the whole motor for every instant, in grams and in millimetres from the front end. The last
    ones are those of the case, so the rest is propellant.
    """
    samples = []
    with suppress(OrkError):    # not every file has them
        samples = [(1e-3 * _quantity(p, "m"), length - 1e-3 * _quantity(p, "cg")) for p in engine.iter("eng-data") if engine.get("auto-calc-cg") == "0"]
    if propellant <= 0.0 or all(abs(z - 0.5 * length) < 1e-3 for _, z in samples):     # the file is rounded to millimetres
        return {}
    case, case_cg = loaded - propellant, min(max(samples[-1][1], 0.0), length)

    def grain_cg(left: float) -> float:
        """When about this much propellant is left."""
        mass, z = min(samples, key=lambda sample: abs(sample[0] - case - left))
        return case_cg + (z - case_cg) * mass / max(mass - case, 0.1 * propellant)

    centre = round(min(max(grain_cg(propellant), 0.1 * length), 0.9 * length), 6)     # the grain has to fit in
    # What burns from the nozzle on has its centre a quarter of its length further ahead when half of it is gone.
    burn = "end" if grain_cg(0.5 * propellant) - centre > 0.1 * length else "core"
    return {"case_cg": round(case_cg, 6), "propellant_offset": centre, "propellant_length": round(2.0 * min(centre, length - centre), 9), "burn": burn}


def _quantity(el: ET.Element, key: str) -> float:
    """An entry of an engine file, none of which can be negative."""
    text = el.get(key, "")
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0.0 <= value < math.inf:
        raise OrkError(f"unusable {key}={text!r} in <{el.tag}>")
    return value


# --- small readers ------------------------------------------------------------------------


def _text(el: ET.Element, tag: str, default: str | None = None) -> str | None:
    child = el.find(tag)
    return default if child is None or child.text is None or not child.text.strip() else child.text.strip()


def _flag(el: ET.Element, tag: str) -> bool:
    return _text(el, tag) == "true"


def _automatic(el: ET.Element, tag: str) -> bool:
    return _text(el, tag, "auto").startswith("auto")


def _children(el: ET.Element) -> list[ET.Element]:
    sub = el.find("subcomponents")
    return [] if sub is None else list(sub)


def _descendants(el: ET.Element, *, skip: tuple[str, ...] = ()) -> Iterator[ET.Element]:
    """Components inside ``el`` in file order, without entering those tagged ``skip``."""
    for child in _children(el):
        if child.tag not in skip:
            yield child
            yield from _descendants(child, skip=skip)


def _motor_for(el: ET.Element, configuration: str) -> ET.Element | None:
    """The ``<motor>`` that the component holds in a flight configuration."""
    return next((m for m in el.findall("motormount/motor") if m.get("configid") == configuration and _text(m, "designation")), None)


def _plugged(motor: ET.Element) -> bool:
    return _text(motor, "delay", "none") == "none"


def _axes_to_body(axes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Lateral positions (y, z) of the file in Ember's body x and y."""
    return [(round(y, 9), round(0.0 - z, 9)) for y, z in axes]


def _cluster(pattern: str) -> list[tuple[float, float]] | None:
    """Tube centres (y, z) of a named cluster, in units of the tube spacing; None for an unknown name.

    ``n-row`` is a line, ``n-ring`` a regular polygon whose neighbours touch, ``n-star`` one tube
    in the middle of n at unit distance. The two patterns of nine are spaced 1.4 apart.
    """
    if pattern == "single":
        return [(0.0, 0.0)]
    if pattern == "9-grid":
        return [(1.4 * y, 1.4 * z) for z in (1, 0, -1) for y in (-1, 0, 1)]
    if pattern == "9-star":
        return [(0.0, 0.0), *_polygon(8, 1.4, 0.0)]
    known = re.fullmatch("([2-6])-(row|ring|star)", "2-row" if pattern == "double" else pattern)
    if known is None:
        return None
    n, kind = int(known[1]), known[2]
    first = math.pi / 4 if n == 4 else math.pi / 2
    if kind == "row":
        return [(i - (n - 1) / 2, 0.0) for i in range(n)]
    return _polygon(n, 0.5 / math.sin(math.pi / n), first) if kind == "ring" else [(0.0, 0.0), *_polygon(n, 1.0, first)]


def _polygon(n: int, radius: float, first: float) -> list[tuple[float, float]]:
    return [(radius * math.cos(first + 2 * math.pi * i / n), radius * math.sin(first + 2 * math.pi * i / n)) for i in range(n)]


def _fillet(fillet: float, body: float) -> tuple[float, float]:
    """Cross-section of the fillet between a thin fin and a tube of radius ``body``, and its centroid's distance from the tube axis.

    The fillet circle touches the tube and the fin plane, so its centre, the tube centre and
    the foot of the perpendicular on the fin form a right triangle. The fillet is what the
    sectors of the two circles leave of it.
    """
    reach = fillet + body
    foot = math.sqrt(reach**2 - fillet**2)
    at_tube = math.asin(fillet / reach)
    at_fillet = math.pi / 2 - at_tube
    area = (foot * fillet - body**2 * at_tube - fillet**2 * at_fillet) / 2
    moment = (foot**2 * fillet - body**3 * math.sin(at_tube) + fillet**3 * (1 - math.cos(at_fillet))) / 3 - foot * fillet**2 * at_fillet / 2
    return area, moment / area


# --- the component tree -------------------------------------------------------------------


@dataclass
class _Body:
    """An external component of a stack, with its position and automatic sizes worked out."""

    el: ET.Element
    name: str
    x: float                 # m aft of the nose tip, fore end
    length: float
    fore: float              # m, outer radii
    aft: float
    wall: float | None       # m, None is solid
    gap: float               # m, between the outer surface and what fits inside
    shape: NoseShape = "conical"
    param: float | None = None
    spec: BodyComponent | None = None   # what it became

    @property
    def aft_x(self) -> float:
        return self.x + self.length

    @cached_property
    def _profile(self) -> tuple[np.ndarray, np.ndarray]:
        if self.fore == 0.0:
            return nose_profile(self.shape, self.param, self.length, self.aft)
        if self.aft == 0.0:
            x, r = nose_profile(self.shape, self.param, self.length, self.fore)
            return (self.length - x)[::-1], r[::-1]
        return transition_profile(self.shape, self.param, self.length, self.fore, self.aft)

    def radius(self, x: float) -> float:
        """Outer radius at ``x`` metres from the nose tip, or at the nearer end."""
        return self.fore if self.fore == self.aft else float(np.interp(x - self.x, *self._profile))

    def bore(self, x: float) -> float:
        return max(self.radius(x) - self.gap, 0.0)


@dataclass(frozen=True)
class _Charge:
    """A motor whose burnout or ejection charge may set something off."""

    mount: str               # name of the Ember motor mount
    motor: str               # designation
    burnout: float           # s after the event that lights it, not counting the burn if the file has no thrust curve
    delay: float | None      # s from burnout to ejection, None when plugged


@dataclass
class _Frame:
    """What a component hands down to the ones inside it."""

    el: ET.Element           # the enclosing component
    body: _Body              # external component that the parts are attached to
    x: float                 # m aft of the nose tip, fore end of the enclosing component
    length: float
    bore: Callable[[float], float]                 # m, room inside at a distance x from the nose tip
    charges: list[_Charge]                         # that can blow out a recovery device here
    axes: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.0)])  # (y, z) of every copy, m
    weightless: bool = False                       # an override further out already includes this mass
    cg_x: float | None = None                      # an override further out puts every CG here
    tubes: list[tuple[float, float, float]] | None = None  # fore end, aft end and radius of its inner tubes, once needed


@dataclass
class _Mounted:
    """A motor waiting to be tied to the events of the other stages."""

    el: ET.Element           # the component with the <motormount>
    motor: ET.Element
    nozzle_x: float          # m aft of the nose tip
    axes: list[tuple[float, float]]


class _Importer:
    def __init__(self, archive: _Archive, configuration: str | None):
        self.archive = archive
        self.document = archive.design()
        self.rocket = self.document.find("rocket")
        self.warnings: dict[str, None] = {}                     # keys only: a set that keeps its order
        self.motors: dict[str, dict] = {}
        self._mount_names: dict[ET.Element, str] = {}
        self._curves: dict[str, ThrustCurve | None] = {}        # by digest
        self._names: dict[str, int] = {}                        # of components and mounts, see _numbered
        self._stage_names: dict[str, int] = {}
        self.configurations = self._list_configurations()
        self.chosen = self._choose(configuration)
        self.bodies = self._bodies([b for s in self._stage_elements() for b in _children(s) if b.tag in BODY_TAGS], 0.0)
        self.length = self.bodies[-1].aft_x if self.bodies else 0.0
        self.stages = self._active_stages()                     # uppermost first
        self.charges = [self._charges(el, pods=True) for el in self.stages]

    # -- whole vehicle ---------------------------------------------------------------------

    def vehicle(self) -> VehicleSpec:
        stages = []
        for i, el in enumerate(self.stages):
            members = set(_children(el))
            bodies = [b for b in self.bodies if b.el in members]
            if bodies:
                stages.append(self._stage(i, bodies))
            else:
                self._warn(el, "has no external components and was left out")
        if not stages:
            raise OrkError(f"{self.archive.path.name} has no stage with external components")
        self._note_the_rest()
        return VehicleSpec(
            name=_text(self.rocket, "name") or self.archive.path.stem, description=_text(self.rocket, "comment", ""), stages=stages,
            metadata={
                "source": {"format": "OpenRocket", "file": self.archive.path.name, "version": self.document.get("version", ""),
                           "creator": self.document.get("creator", "")},
                "designer": _text(self.rocket, "designer", ""),
                "kit": _text(self.rocket, "kitname", ""),
                "revision": _text(self.rocket, "revision", ""),
                "configuration": self.configurations.get(self.chosen, ""),
                "configurations": list(self.configurations.values()),
                "motors": self.motors,
                "import_warnings": list(self.warnings),
            },
        )

    def _list_configurations(self) -> dict[str, str]:
        """Names of the flight configurations by id.

        One without a name of its own is labelled by its motors, stage by stage, the way
        OpenRocket does it: ``[C6-5]`` or ``[H148R-0; 2× E12-0]``.
        """
        stages = [defaultdict(Counter) for _ in self._numbered_stages()]
        for stage, el in zip(stages, self._numbered_stages()):
            for configuration, motor, n in self._motors_in(el, self._copies(el, 2) if el.tag in BOOSTER_TAGS else 1):
                stage[configuration][motor] += n
        out = {}
        for el in self.rocket.findall("motorconfiguration"):
            key = el.get("configid", "")
            labels = [", ".join(f"{n}× {motor}" if n > 1 else motor for motor, n in sorted(stage[key].items())) or "None" for stage in stages]
            motors = "No motors" if set(labels) <= {"None"} else "; ".join(labels)
            out[key] = _text(el, "name", "[{motors}]").replace("{motors}", motors)
        return out

    def _motors_in(self, el: ET.Element, times: int) -> Iterator[tuple[str, str, int]]:
        """Configuration, name and number of all motors in a stage, with its pods but not its boosters."""
        for child in _children(el):
            if child.tag in BOOSTER_TAGS:
                continue
            tubes = _cluster(_text(child, "clusterconfiguration", "single")) or [None]
            for motor in child.findall("motormount/motor"):
                if _text(motor, "designation"):
                    delay = "P" if _plugged(motor) else format(self._number(motor, "delay"), "g")
                    yield motor.get("configid", ""), f"{_text(motor, 'designation')}-{delay}", times * len(tubes)
            yield from self._motors_in(child, times * (self._copies(child, 2) if child.tag == "podset" else 1))

    def _choose(self, wanted: str | None) -> str:
        if wanted is not None:
            plain = lambda name: name.strip("[] ").replace("×", "x").lower()  # noqa: E731
            for key, name in self.configurations.items():
                if wanted == key or plain(wanted) == plain(name):
                    return key
            raise OrkError(f"no flight configuration {wanted!r} in {self.archive.path.name}; it has {', '.join(self.configurations.values()) or 'none'}")
        selected = (c.get("configid", "") for c in self.rocket.findall("motorconfiguration") if c.get("default") == "true")
        return next(selected, next(iter(self.configurations), ""))

    def _numbered_stages(self) -> list[ET.Element]:
        """All stages in the order in which the file numbers them, strap-on boosters included."""
        return [e for e in _descendants(self.rocket) if e.tag in ("stage", *BOOSTER_TAGS)]

    def _stage_elements(self) -> list[ET.Element]:
        return [s for s in _children(self.rocket) if s.tag == "stage"]

    def _active_stages(self) -> list[ET.Element]:
        """Centreline stages flown in the chosen configuration."""
        numbers = {el: str(i) for i, el in enumerate(self._numbered_stages())}
        chosen = next((c for c in self.rocket.findall("motorconfiguration") if c.get("configid") == self.chosen), None)
        off = set() if chosen is None else {s.get("number") for s in chosen.findall("stage") if s.get("active") == "false"}
        stages = self._stage_elements()
        active = [el for el in stages if numbers[el] not in off] or stages[:1]
        for el in stages:
            if el not in active:
                self._warn(el, "is switched off in this flight configuration and was left out")
        return active

    def _note_the_rest(self) -> None:
        """Content that has no place in a vehicle, wherever it is in the file."""
        for el in _descendants(self.rocket):
            if self._optional(el, "overridecd") is not None:
                self._warn(el, "has a drag coefficient override, which was not imported")
        simulations = self.document.findall("simulations/simulation")
        if simulations:
            self.warnings[f"{_count(len(simulations), 'stored simulation')} with launch conditions and results not imported"] = None
        if _text(self.rocket, "referencetype", "maximum") != "maximum":
            self.warnings["coefficients refer to the largest body diameter here, not to the reference length chosen in the file"] = None

    # -- stages ----------------------------------------------------------------------------

    def _stage(self, i: int, bodies: list[_Body]) -> Stage:
        el, aft_x = self.stages[i], bodies[-1].aft_x
        body, parts, mounted = self._stack(el, bodies)
        stage = Stage(name=_numbered(_text(el, "name", "stage"), self._stage_names), body=body, parts=parts,
                      motors=[self._mount(m, aft_x, self._ignition(m.el, i)) for m in mounted])
        if i > 0:
            stage.separation = self._separation(i)
        stage.measured = self._measured(el, stage, bodies)
        return stage

    def _stack(self, el: ET.Element, bodies: list[_Body]) -> tuple[list[BodyComponent], list[Part], list[_Mounted]]:
        """External components of the stage or pod ``el`` and everything attached to or inside them."""
        charges = self._charges(el, pods=False)
        body: list[BodyComponent] = []
        parts: list[Part] = []
        mounted: list[_Mounted] = []
        for b in bodies:
            try:
                component, extras = self._external(b)
            except ValidationError as e:
                raise OrkError(f"{b.name} in {self.archive.path.name} cannot be built: {_problem(e)}") from e
            outside = _Frame(el, b, b.x, b.length, b.bore, charges)
            b.spec, *extras = self._fold(b.el, outside, b.x, b.aft_x, component, extras)
            body.append(b.spec)
            parts += extras
            mounted += self._motor_in(b.el, b.x, b.length, outside.axes)
            parts += self._contents(self._inside(b.el, outside, b.x, b.length, b.bore, outside.axes), mounted)
        # Pods and boosters may hang on the stage itself instead of on one of its tubes.
        parts += self._contents(_Frame(el, bodies[-1], bodies[0].x, bodies[-1].aft_x - bodies[0].x, bodies[-1].bore, charges), mounted)
        return body, parts, mounted

    def _measured(self, el: ET.Element, stage: Stage, bodies: list[_Body]) -> MeasuredMass | None:
        """Overrides on a whole stage as a bench measurement of its airframe.

        An override that does not cover the components adds to them, as in OpenRocket.
        """
        mass, cg = self._override_mass(el), self._optional(el, "overridecg")
        covers_cg = cg is not None and self._covers_children(el, "cg")
        if mass is None and not covers_cg:
            return None
        parts, length = _airframe_mass(stage), bodies[-1].aft_x - bodies[0].x
        z = parts.cg[2] if cg is None else length - cg
        if mass is None or not self._covers_children(el, "mass"):
            added = mass or 0.0
            mass = parts.mass + added
            z = z if covers_cg or mass <= 0 else (parts.mass * parts.cg[2] + added * z) / mass
        mass, inertia = max(mass, 1e-6), None
        if parts.mass <= 0:
            self._warn(el, "has a mass although its components have none; its inertia is that of a uniform cylinder")
            r = max(max(b.fore, b.aft) for b in bodies)
            across, along = mass * (r**2 / 4 + length**2 / 12), mass * r**2 / 2
            inertia = (across, across, along)
        return MeasuredMass(mass=mass, cg=(round(parts.cg[0], 9), round(parts.cg[1], 9), round(z, 9)), inertia=inertia)

    def _bodies(self, elements: list[ET.Element], x: float) -> list[_Body]:
        """A stack of external components whose first one starts at ``x``."""
        self._limit(len(elements))
        out = []
        for el, (fore, aft) in zip(elements, self._end_radii(elements)):
            length = self._number(el, "length")
            if length <= 0 and _children(el):  # a "phantom" tube, used to hang fins where there is no airframe
                length, fore = POINT, out[-1].aft if out else max(fore, POINT / 2)
                aft = fore
            elif length <= 0:
                self._warn(el, "has no length and was left out")
                continue
            wall: float | None = max(self._number(el, "thickness", DEFAULT_WALL) if _text(el, "thickness") != "filled" else math.inf, THIN)
            # OpenRocket lets automatic sizes inside a solid cone leave room for its default wall.
            gap = DEFAULT_WALL if math.isinf(wall) and el.tag != "bodytube" else wall
            if wall >= max(fore, aft):
                wall = None
            shape = "conical" if el.tag == "bodytube" else SHAPES.get(_text(el, "shape", "ogive"))
            if shape is None:
                self._warn(el, f"has the unknown shape {_text(el, 'shape')!r}; imported as a cone")
                shape = "conical"
            param = self._optional(el, "shapeparameter") if shape in ("ogive", "power", "parabolic", "haack") else None
            if shape == "power" and param is not None and param < LEAST_EXPONENT:
                self._warn(el, f"ends in a flat face, a power series with the exponent {param:g}; imported with {LEAST_EXPONENT:g}")
                param = LEAST_EXPONENT
            out.append(_Body(el, self._unique(_text(el, "name", el.tag)), x, length, fore, aft, wall, gap, shape, param))
            x += length
        return out

    def _end_radii(self, elements: list[ET.Element]) -> list[tuple[float, float]]:
        """Fore and aft outer radius of each component; automatic ones copy a neighbour.

        The file also stores what an automatic radius came to, but OpenRocket works it out again
        and the number can be out of date, so it only serves when there is no neighbour to copy.
        """
        stored: list[tuple[float | None, float | None]] = []
        given: list[tuple[float | None, float | None]] = []
        for el in elements:
            if el.tag == "nosecone":
                tags = ("aftradius", None) if _flag(el, "isflipped") else (None, "aftradius")
            else:
                tags = ("radius", "radius") if el.tag == "bodytube" else ("foreradius", "aftradius")
            stored.append(tuple(0.0 if tag is None else self._size(el, tag) for tag in tags))
            given.append(tuple(None if tag and _automatic(el, tag) else r for tag, r in zip(tags, stored[-1])))

        def neighbour(i: int, step: int) -> float | None:
            """Nearest given radius in one direction, looking through automatic tubes."""
            j = i + step
            while 0 <= j < len(given):
                facing = given[j][0 if step > 0 else 1]
                if facing is not None or elements[j].tag != "bodytube":
                    return facing
                j += step
            return None

        out = []
        for i, el in enumerate(elements):
            fore, aft = given[i]
            if el.tag == "bodytube":
                fore = aft = next((r for r in (fore, neighbour(i, -1), neighbour(i, 1)) if r is not None), None)
            fore, aft = neighbour(i, -1) if fore is None else fore, neighbour(i, 1) if aft is None else aft
            out.append(tuple(next(r for r in (now, before, DEFAULT_RADIUS) if r is not None) for now, before in zip((fore, aft), stored[i])))
        return out

    # -- external components ---------------------------------------------------------------

    def _external(self, b: _Body) -> tuple[BodyComponent, list[Part]]:
        """A body component, and the parts needed for what its counterpart in the schema lacks."""
        el = b.el
        skin = {"name": b.name, "length": b.length, "material": self._material(el)[0], "finish": self._finish(el), **self._look(el)}
        if el.tag == "bodytube":
            return BodyTube(diameter=2 * b.fore, wall_thickness=b.fore if b.wall is None else b.wall, **skin), []
        if b.fore == 0.0:  # a nose cone, or a transition starting from a point, which is the same shape
            length, radius, wall = self._shoulder(el, "aft")
            component = NoseCone(shape=b.shape, shape_param=b.param, diameter=2 * b.aft, wall_thickness=b.wall, shoulder_length=length,
                                 shoulder_diameter=2 * radius, shoulder_wall_thickness=wall or None, **skin)
            return component, self._shoulder_parts(b, "aft", "aft", cap_only=True)
        # An ogive or parabola tangent to the wider end is the same curve either way.
        same = b.shape == "conical" or (b.shape in ("ogive", "parabolic") and b.param in (None, 1.0))
        if el.tag == "transition" and not same and _text(el, "shapeclipped") != "true":
            self._warn(el, "uses an unclipped profile; ours is cut from a full nose shape, so the contour differs slightly")
        component = Transition(shape=b.shape, shape_param=b.param, fore_diameter=max(2 * b.fore, POINT), aft_diameter=max(2 * b.aft, POINT),
                               wall_thickness=b.wall, **skin)
        if el.tag == "nosecone":  # a flipped nose cone: its base, and the shoulder, face forward
            return component, self._shoulder_parts(b, "aft", "fore")
        return component, self._shoulder_parts(b, "fore", "fore") + self._shoulder_parts(b, "aft", "aft")

    def _shoulder(self, el: ET.Element, prefix: str) -> tuple[float, float, float]:
        """Length, outer radius and wall; zeros when there is none or it has no wall to weigh."""
        length, radius, wall = (self._number(el, f"{prefix}shoulder{q}") for q in ("length", "radius", "thickness"))
        if length > 0 and radius > 0 and wall > 0:
            return length, radius, min(wall, radius)
        if length > 0:
            self._warn(el, "has a shoulder with zero diameter or wall thickness, which OpenRocket does not weigh; the shoulder was left out")
        return 0.0, 0.0, 0.0

    def _shoulder_parts(self, b: _Body, prefix: str, end: str, *, cap_only: bool = False) -> list[Part]:
        """A shoulder and the disc closing it, as internal parts hanging off one end of ``b``."""
        if cap_only and not _flag(b.el, f"{prefix}shouldercapped"):
            return []
        length, radius, wall = self._shoulder(b.el, prefix)
        if length == 0.0:
            return []
        common = {"parent": b.name, "material": self._material(b.el)[0], "placement": Placement(anchor=end, offset=length if end == "fore" else -length)}
        parts: list[Part] = []
        if not cap_only:
            parts.append(InnerTube(name=self._unique(f"{b.name} {end} shoulder"), length=length, diameter=2 * radius, wall_thickness=wall, **common))
        if _flag(b.el, f"{prefix}shouldercapped") and wall < radius:
            parts.append(Bulkhead(name=self._unique(f"{b.name} {end} shoulder cap"), thickness=wall, diameter=2 * (radius - wall), **common))
        return parts

    # -- parts -----------------------------------------------------------------------------

    def _contents(self, frame: _Frame, mounted: list[_Mounted]) -> list[Part]:
        """Everything inside or attached to the component that ``frame`` describes."""
        parts: list[Part] = []
        for child in _children(frame.el):
            if child.tag in BODY_TAGS:
                continue
            try:
                parts += self._part(child, frame, mounted)
            except ValidationError as e:
                self._warn(child, f"was left out: {_problem(e)}")
        return parts

    def _part(self, el: ET.Element, frame: _Frame, mounted: list[_Mounted]) -> list[Part]:
        match el.tag:
            case "innertube" | "tubecoupler" | "engineblock" | "centeringring" | "bulkhead":
                return self._ring(el, frame, mounted)
            case "trapezoidfinset" | "ellipticalfinset" | "freeformfinset":
                return self._fins(el, frame)
            case "tubefinset":
                return self._tube_fins(el, frame)
            case "launchlug":
                return self._launch_lugs(el, frame)
            case "railbutton":
                return self._rail_buttons(el, frame)
            case "masscomponent" | "shockcord":
                return self._mass(el, frame, mounted)
            case "parachute" | "streamer":
                return self._recovery(el, frame)
            case "podset":
                return self._pods(el, frame, mounted)
            case tag if tag in BOOSTER_TAGS:
                self._warn(el, "is a set of strap-on boosters, which are not supported; only the core vehicle was imported")
            case _:
                self._warn(el, f"is a component of unknown type <{el.tag}> and was left out")
        return []

    def _ring(self, el: ET.Element, frame: _Frame, mounted: list[_Mounted]) -> list[Part]:
        """Tubes, couplers, engine blocks, centring rings and bulkheads, with what is inside them."""
        length = self._number(el, "length")
        x = self._fore_x(el, length, frame)
        outer = self._outer_radius(el, x, length, frame)
        inner = self._inner_radius(el, x, length, outer, frame)
        axes = [(y0 + y, z0 + z) for y0, z0 in frame.axes for y, z in self._own_axes(el, outer)]
        parts: list[Part] = []
        if length <= 0 or outer <= 0:
            self._warn(el, "has no size and was left out")
        elif len(axes) == 1 and math.hypot(*axes[0]) < CENTRED:
            parts = [self._coaxial(el, frame, x, length, outer, inner)]
        else:
            parts = self._off_axis(el, frame, x, length, outer, inner, axes)
        mounted += self._motor_in(el, x, length, axes)
        # OpenRocket moves the contents of an inner tube with it, but not those of an offset coupler or mass.
        inside = self._inside(el, frame, x, length, lambda _: inner, axes if el.tag == "innertube" else frame.axes)
        return parts + self._contents(inside, mounted)

    def _coaxial(self, el: ET.Element, frame: _Frame, x: float, length: float, outer: float, inner: float) -> InnerTube | Bulkhead:
        """A tube, or a row of equal rings, on the centreline."""
        common = {"diameter": 2 * outer, "material": self._material(el)[0]}
        if el.tag in ("innertube", "tubecoupler"):
            return InnerTube(length=length, wall_thickness=max(round(outer - inner, 9), THIN), **common,
                             **self._weight(el, frame, x, x + length), **self._attached(el, frame, x, length))
        copies, spacing = self._copies(el), self._number(el, "instanceseparation")
        fore, extent = min(x, x + (copies - 1) * spacing), (copies - 1) * abs(spacing) + length
        return Bulkhead(thickness=length, inner_diameter=2 * max(min(inner, outer - THIN), 0.0), count=copies, spacing=abs(spacing), **common,
                        **self._weight(el, frame, x, fore + extent), **self._attached(el, frame, fore, extent))

    def _off_axis(self, el: ET.Element, frame: _Frame, x: float, length: float, outer: float, inner: float, axes: list[tuple[float, float]]) -> list[Part]:
        """Tubes or rings away from the centreline, where only a mass part can be: one for each copy on each axis."""
        copies, spacing = self._copies(el), self._number(el, "instanceseparation")
        self._limit(copies * len(axes))
        if len(frame.axes) == 1:
            self._warn(el, f"is off the centreline; imported as {_count(copies * len(axes), 'mass part')} of the same size")
        share = copies * len(axes) // len(frame.axes)
        mass = round(self._material(el)[1] * math.pi * (outer**2 - inner**2) * length, 9)
        return [
            MassPart(kind="structure", mass=mass, length=length, diameter=2 * outer, offset_xy=xy,
                     **self._weight(el, frame, x, fore + length, share=share), **self._attached(el, frame, fore, length))
            for fore in (x + i * spacing for i in range(copies)) for xy in _axes_to_body(axes)
        ]

    def _own_axes(self, el: ET.Element, outer: float) -> list[tuple[float, float]]:
        """Lateral positions (y, z) of a component relative to its parent, one per cluster tube."""
        distance, toward = self._number(el, "radialposition"), math.radians(self._number(el, "radialdirection"))
        y0, z0 = distance * math.cos(toward), distance * math.sin(toward)
        pattern = _text(el, "clusterconfiguration", "single")
        points = _cluster(pattern)
        if points is None:
            self._warn(el, f"has the unknown cluster pattern {pattern!r}; imported as a single tube")
            return [(y0, z0)]
        turn = math.radians(self._number(el, "clusterrotation")) - toward
        spacing = 2 * outer * self._number(el, "clusterscale", 1.0)
        c, s = math.cos(turn), math.sin(turn)
        return [(y0 + spacing * (y * c + z * s), z0 + spacing * (z * c - y * s)) for y, z in points]

    def _outer_radius(self, el: ET.Element, x: float, length: float, frame: _Frame) -> float:
        given = self._size(el, "outerradius")
        if given is not None:
            return given
        ends = (min(max(e, frame.x), frame.x + frame.length) for e in (x, x + length))
        return round(min(frame.bore(e) for e in ends), 9)

    def _inner_radius(self, el: ET.Element, x: float, length: float, outer: float, frame: _Frame) -> float:
        if el.tag == "bulkhead":
            return 0.0
        if el.tag != "centeringring":
            return round(max(outer - self._number(el, "thickness"), 0.0), 9)
        given = self._size(el, "innerradius")
        if given is not None:
            return min(given, outer)
        if frame.tubes is None:
            frame.tubes = []
            for sibling in _children(frame.el):
                if sibling.tag == "innertube":
                    size = self._number(sibling, "length")
                    start = self._fore_x(sibling, size, frame)
                    frame.tubes.append((start, start + size, self._number(sibling, "outerradius")))
        # Automatic: the largest inner tube that passes through the ring.
        return min(max((r for fore, aft, r in frame.tubes if fore <= x + length and aft >= x), default=0.0), outer)

    def _fins(self, el: ET.Element, frame: _Frame) -> list[Part]:
        count = self._copies(el, self._number(el, "fincount", 3))
        outline = [(self._attribute(p, "x"), self._attribute(p, "y")) for p in el.findall("finpoints/point")] or None
        chord = outline[-1][0] - outline[0][0] if outline else self._number(el, "rootchord", 0.05)
        x = self._fore_x(el, chord, frame)
        shape = {"trapezoidfinset": "trapezoidal", "ellipticalfinset": "elliptical", "freeformfinset": "freeform"}[el.tag]
        planform = {"points": outline, "span": max(y for _, y in outline)} if outline else {"span": self._number(el, "height")}
        if shape == "trapezoidal":
            planform |= {"tip_chord": self._number(el, "tipchord"), "sweep": self._number(el, "sweeplength")}
        fins = FinSet(
            count=count, shape=shape, root_chord=chord, thickness=max(self._number(el, "thickness"), THIN), section=_text(el, "crosssection", "square"),
            cant_deg=self._number(el, "cant"), rotation_deg=0.0 - self._roll(el), material=self._material(el)[0], finish=self._finish(el),
            **planform, **self._attached(el, frame, x, chord),
        )
        return self._fold(el, frame, x, x + chord, fins, self._fin_roots(el, fins, frame, x))

    def _fin_roots(self, el: ET.Element, fins: FinSet, frame: _Frame, x: float) -> list[Part]:
        """Tabs through the wall and epoxy fillets: one mass part per fin holding both."""
        chord, surface = fins.root_chord, frame.body.radius(x + fins.root_chord / 2)
        height, length, fillet = min(self._number(el, "tabheight"), surface), self._number(el, "tablength"), self._number(el, "filletradius")
        pieces = {}  # mass, station and radius of each centroid
        if height > 0 and length > 0:
            where = el.find("tabposition")
            reference = "center" if where is None else where.get("relativeto")
            start = {"front": 0.0, "top": 0.0, "end": chord - length, "bottom": chord - length}.get(reference, (chord - length) / 2)
            mass = self._material(el)[1] * height * length * fins.thickness
            pieces["tab"] = (mass, x + start + self._number(el, "tabposition") + length / 2, surface - height / 2)
        if min(fillet, surface) > THIN:
            area, radius = _fillet(fillet, surface)
            pieces["fillets"] = (self._material(el, "filletmaterial")[1] * 2 * area * chord, x + chord / 2, radius)
        total = sum(mass for mass, _, _ in pieces.values())
        if total <= 0:
            return []
        centre, radius = (sum(p[0] * p[k] for p in pieces.values()) / total for k in (1, 2))
        return [
            MassPart(name=self._unique(f"{fins.name} {' and '.join(pieces)}"), kind="structure", mass=round(total, 9), length=length or chord,
                     diameter=fins.thickness, offset_xy=(round(radius * math.cos(a), 9), round(radius * math.sin(a), 9)), parent=frame.body.name,
                     placement=self._centred(frame.body, centre))
            for a in (math.radians(fins.rotation_deg + 360 * i / fins.count) for i in range(fins.count))
        ]

    def _tube_fins(self, el: ET.Element, frame: _Frame) -> list[Part]:
        count = self._copies(el, self._number(el, "fincount", 6))
        length = self._number(el, "length")
        x = self._fore_x(el, length, frame)
        surface, half = frame.body.radius(x), math.sin(math.pi / count)
        outer = self._size(el, "radius")
        if outer is None:  # automatic: each tube touches its neighbours
            outer = surface if count < 3 else surface * half / (1 - half)
        inner = max(outer - self._number(el, "thickness"), 0.0)
        mass = round(self._material(el)[1] * math.pi * (outer**2 - inner**2) * length, 9)
        self._warn(el, "is a tube fin set, which is not supported; its mass was kept but not its lift and drag, so the rocket will look less stable than it is")
        first = 0.0 - math.radians(self._roll(el))
        reach, step = surface + outer, 2 * math.pi / count
        return [
            MassPart(kind="structure", mass=mass, length=length, diameter=2 * outer, **self._weight(el, frame, x, x + length, share=count),
                     offset_xy=(round(reach * math.cos(first + i * step), 9), round(reach * math.sin(first + i * step), 9)), **self._attached(el, frame, x, length))
            for i in range(count)
        ]

    def _launch_lugs(self, el: ET.Element, frame: _Frame) -> list[Part]:
        length, outer = self._number(el, "length"), self._number(el, "radius")
        x, count = self._fore_x(el, length, frame, "middle"), self._copies(el)
        step = self._number(el, "instanceseparation")
        return [
            LaunchLug(diameter=2 * outer, wall_thickness=min(max(self._number(el, "thickness"), THIN), outer), length=length, material=self._material(el)[0],
                      angle_deg=self._side(el), **self._weight(el, frame, x, fore + length, share=count), **self._attached(el, frame, fore, length))
            for fore in (x + i * step for i in range(count))
        ]

    def _rail_buttons(self, el: ET.Element, frame: _Frame) -> list[Part]:
        """A pair of buttons, or that many separate protuberances when there are not two."""
        outer, waist, height = (self._number(el, t) for t in ("outerdiameter", "innerdiameter", "height"))
        base, flange, screw = (self._number(el, t) for t in ("baseheight", "flangeheight", "screwheight"))
        # Two discs and a waist, and half an ellipsoid for the screw head.
        volume = math.pi / 4 * (outer**2 * (base + flange + screw * 2 / 3) + waist**2 * max(height - base - flange, 0.0))
        mass = round(self._material(el)[1] * volume, 9)
        count, spacing = self._copies(el), self._number(el, "instanceseparation")
        x = self._fore_x(el, 0.0, frame, "middle")
        if count == 2 and spacing > 0:
            return [RailButtons(diameter=outer, height=height, spacing=spacing, mass=2 * mass, angle_deg=self._side(el), parent=frame.body.name,
                                placement=self._centred(frame.body, x + spacing / 2), **self._weight(el, frame, x, x + spacing + outer / 2), **self._identity(el))]
        return [
            Protuberance(frontal_area=outer * height, length=outer, angle_deg=self._side(el), mass=mass, parent=frame.body.name,
                         placement=self._centred(frame.body, at), **self._weight(el, frame, x, at + outer / 2, share=count), **self._identity(el))
            for at in (x + i * spacing for i in range(count))
        ]

    def _mass(self, el: ET.Element, frame: _Frame, mounted: list[_Mounted]) -> list[Part]:
        length, radius = self._packed(el, frame)
        x = self._fore_x(el, length, frame, "top")
        kind = MASS_KINDS.get(_text(el, "masscomponenttype", ""), "other")
        mass = self._number(el, "mass")
        if el.tag == "shockcord":
            kind, cord = "recovery", self._size(el, "cordlength")
            if cord is None:  # automatic: three times the rocket
                cord = 3 * self.length
            mass = round(self._material(el)[1] * cord, 9)
        axes = [(y0 + y, z0 + z) for y0, z0 in frame.axes for y, z in self._own_axes(el, 0.0)]
        parts: list[Part] = [
            MassPart(kind=kind, mass=mass, length=length, diameter=2 * radius, offset_xy=xy,
                     **self._weight(el, frame, x, x + length), **self._attached(el, frame, x, length))
            for xy in _axes_to_body(axes)
        ]
        # Nothing says how much room there is inside a mass, so OpenRocket gives automatic sizes there no size.
        return parts + self._contents(self._inside(el, frame, x, length, lambda _: 0.0, frame.axes), mounted)

    def _recovery(self, el: ET.Element, frame: _Frame) -> list[Part]:
        """A parachute or streamer, once for every tube of a cluster that it is packed in."""
        length, radius = self._packed(el, frame)
        x, cloth, cd = self._fore_x(el, length, frame, "top"), self._material(el)[1], self._size(el, "cd")
        if el.tag == "streamer":
            long, wide = self._number(el, "striplength", 0.5), self._number(el, "stripwidth", 0.05)
            kind, size = Streamer, {"length": long, "width": wide, "cd": cd, "placement": self._centred(frame.body, x + length / 2)}
            mass, aft_x = cloth * long * wide, x + (length + wide) / 2  # rolled up around the middle of its packed length
        else:
            diameter, line = self._number(el, "diameter", 0.3), self._size(el, "linelength", 0.3)
            line = 1.5 * diameter if line is None else line
            cords = self._number(el, "linecount", 6) * line * self._material(el, "linematerial")[1]
            kind, size = Parachute, {"diameter": diameter, "cd": 0.8 if cd is None else cd, "line_length": line, "packed_length": max(length, 1e-3),
                                     "packed_diameter": max(2 * radius, 1e-3), "placement": self._placement(el, x, length, frame)}
            mass, aft_x = cloth * math.pi / 4 * diameter**2 + cords, x + length
        common = {"mass": round(mass, 9), "parent": frame.body.name}
        parts: list[Part] = []
        for xy in _axes_to_body([(y0 + y, z0 + z) for y0, z0 in frame.axes for y, z in self._own_axes(el, 0.0)]):
            weight = self._weight(el, frame, x, aft_x)
            if math.hypot(*xy) > CENTRED:  # only a mass part can carry its mass off the centreline
                parts.append(MassPart(name=self._unique(f"{_text(el, 'name', el.tag)} packed"), kind="recovery", length=length, diameter=2 * radius, offset_xy=xy,
                                      placement=self._placement(el, x, length, frame), **self._weight(el, frame, x, x + length), **common))
                weight = {"mass_override": 0.0}
            parts.append(kind(trigger=self._trigger(el, frame.charges), **size, **weight, **self._identity(el), **common))
        return parts

    def _pods(self, el: ET.Element, frame: _Frame, mounted: list[_Mounted]) -> list[Part]:
        """What the schema can hold of a set of pods: their mass, motors and recovery devices."""
        elements = [b for b in _children(el) if b.tag in BODY_TAGS]
        length = sum(self._number(b, "length") for b in elements)
        bodies = self._bodies(elements, self._fore_x(el, length, frame))
        if not bodies:
            self._warn(el, "is empty and was left out")
            return []
        body, parts, motors = self._stack(el, bodies)
        pod = _airframe_mass(Stage(name="pod", body=body, parts=parts))
        widest = max(max(b.fore, b.aft) for b in bodies)
        count, reach = self._copies(el, 2), self._pod_reach(el, frame, widest)
        turns = [math.radians(self._roll(el) + 360 * i / count) for i in range(count)]
        outward = lambda y, z: [((reach + y) * math.cos(a) - z * math.sin(a), (reach + y) * math.sin(a) + z * math.cos(a)) for a in turns]  # noqa: E731
        self._warn(el, f"became {_count(count, 'mass part')}{' with motors' * bool(motors)}; the lift and drag of the pods and their fins are missing")
        self._limit(count * sum(len(m.axes) for m in motors))
        mounted += [_Mounted(m.el, m.motor, m.nozzle_x, [p for axis in m.axes for p in outward(*axis)]) for m in motors]

        override, cg_x = self._override_mass(el), self._cg_x(el, bodies[0].x, frame)
        mass = 0.0 if frame.weightless else pod.mass if override is None else override / count
        centre = self._centred(frame.body, bodies[-1].aft_x - pod.cg[2] if cg_x is None else cg_x)
        size = _equivalent_cylinder(pod)
        out: list[Part] = [
            MassPart(kind="structure", mass=round(mass, 9), offset_xy=xy, parent=frame.body.name, placement=centre, **size, **self._identity(el))
            for xy in _axes_to_body(outward(pod.cg[0], -pod.cg[1]))
        ]
        # Pods stay on, so the drag of their recovery devices acts on the vehicle; their mass is counted above.
        for part in parts:
            if isinstance(part, (Parachute, Streamer)):
                moved = {"parent": frame.body.name, "placement": centre, "mass_override": 0.0, "cg_override": None}
                out += [part.model_copy(update={**moved, "name": self._unique(part.name)}) for _ in range(count)]
        return out

    def _pod_reach(self, el: ET.Element, frame: _Frame, widest: float) -> float:
        """Distance of the pod axes from the vehicle axis, by OpenRocket's radial position methods."""
        where = el.find("radiusoffset")
        method, gap = ("relative", 0.0) if where is None else (where.get("method"), self._number(el, "radiusoffset"))
        touching = widest + (frame.body.fore if frame.el.tag == "bodytube" else 0.0)
        return {"free": gap, "coaxial": 0.0, "relative": touching + gap}.get(method, touching)

    # -- motors and events -----------------------------------------------------------------

    def _motor_in(self, el: ET.Element, x: float, length: float, axes: list[tuple[float, float]]) -> list[_Mounted]:
        motor = _motor_for(el, self.chosen)
        return [] if motor is None else [_Mounted(el, motor, x + length + self._number(el.find("motormount"), "overhang"), axes)]

    def _mount_name(self, el: ET.Element) -> str:
        if el not in self._mount_names:
            self._mount_names[el] = self._unique(f"{_text(el, 'name', el.tag)} motor")
        return self._mount_names[el]

    def _mounts(self, assembly: ET.Element, *, pods: bool) -> list[ET.Element]:
        """Components with a motor in a stage or pod set, including or not the pods attached to it."""
        inside = _descendants(assembly, skip=BOOSTER_TAGS if pods else ("podset", *BOOSTER_TAGS))
        return [e for e in inside if _motor_for(e, self.chosen) is not None]

    def _charges(self, assembly: ET.Element, *, pods: bool) -> list[_Charge]:
        """Motors that something in a stage or pod set can wait for.

        In OpenRocket an ejection charge blows out what is in the same stage or pod set, while
        separation and the ignition of the next stage also follow the motors in the stage's pods.
        """
        out = []
        for el in self._mounts(assembly, pods=pods):
            motor, (event, wait) = _motor_for(el, self.chosen), self._lighting(el)
            if event != "never":
                curve = self._embedded(el, motor)
                out.append(_Charge(self._mount_name(el), _text(motor, "designation"), wait + (curve.time[-1] if curve else 0.0),
                                   None if _plugged(motor) else self._number(motor, "delay")))
        return out

    def _first(self, el: ET.Element, charges: list[_Charge], *, ejection: bool) -> _Charge | None:
        """The motor that burns out, or fires its ejection charge, before the others; None if none does."""
        when = {c: c.burnout + (c.delay if ejection else 0.0) for c in charges if not ejection or c.delay is not None}
        if not when:
            return None
        first = min(when, key=when.get)
        if len({(c.motor, t) for c, t in when.items()}) > 1:
            self._warn(el, f"can be set off by {len(when)} different motors; it was tied to '{first.mount}', which should be the first")
        return first

    def _mount(self, m: _Mounted, aft_x: float, ignition: Ignition) -> MotorMount:
        name = self._mount_name(m.el)
        text = {k: _text(m.motor, k, "") for k in ("manufacturer", "designation", "type", "digest", "delay")}
        self.motors[name] = {**text, "diameter": self._number(m.motor, "diameter"), "length": self._number(m.motor, "length")}
        motor: MotorRef | None = self._embedded(m.el, m.motor)
        if motor is None:
            motor = f"{text['manufacturer']} {text['designation']}".strip()
            self._warn(m.el, f"needs the {motor} from the motor library, since the file has no usable thrust curve for it")
        return MotorMount(name=name, motor=motor, station=round(aft_x - m.nozzle_x, 9), positions=_axes_to_body(m.axes),
                          nozzle_exit_diameter=self._number(m.motor, "nozzleexitdiameter") or None, ignition=ignition)

    def _embedded(self, el: ET.Element, motor: ET.Element) -> ThrustCurve | None:
        """Thrust curve that the file holds for the motor in ``el``."""
        digest = _text(motor, "digest", "")
        if digest not in self._curves:
            self._curves[digest] = None
            try:
                self._curves[digest] = self.archive.thrust_curve(digest)
            except ValueError as e:
                self._warn(el, f"has a damaged thrust curve for the {_text(motor, 'designation')}: {_problem(e)}")
        return self._curves[digest]

    def _configured(self, el: ET.Element, tag: str) -> ET.Element:
        """Where to read event settings: those of the chosen configuration, or the defaults on ``el``."""
        return next((c for c in el.findall(tag) if c.get("configid") == self.chosen), el)

    def _lighting(self, el: ET.Element) -> tuple[str, float]:
        """The event that lights the motor in ``el``, in OpenRocket's words, and the delay after it."""
        settings = self._configured(el.find("motormount"), "ignitionconfiguration")
        return _text(settings, "ignitionevent", "automatic"), self._number(settings, "ignitiondelay")

    def _ignition(self, el: ET.Element, i: int) -> Ignition:
        """What lights the motor in ``el``, which belongs to stage ``i``."""
        event, delay = self._lighting(el)
        lowest = i + 1 == len(self.stages)
        if event == "automatic":
            event = "launch" if lowest else "ejectioncharge"
        return self._event(el, "its motor never lights", event, delay, [] if lowest else self.charges[i + 1])

    def _separation(self, i: int) -> Ignition:
        """What makes stage ``i`` drop off the one above it."""
        el = self.stages[i]
        settings = self._configured(el, "separationconfiguration")
        event, delay = _text(settings, "separationevent", "ejection"), self._number(settings, "separationdelay")
        if event == "altitudedescending":
            return Ignition(event="altitude", altitude=self._number(settings, "separationaltitude", 200.0), delay=delay)
        if event in ("ignition", "upperignition"):  # the same moment as whatever lights the first motor there
            other = i if event == "ignition" else i - 1
            lit = [x for x in (self._ignition(mount, other) for mount in self._mounts(self.stages[other], pods=True)) if x.event != "never"]
            if not lit:
                self._warn(el, "waits for the ignition of a motor, but none lights there in this configuration, so it never separates")
                return Ignition(event="never")
            first = min(lit, key=lambda x: x.delay)
            return first.model_copy(update={"delay": first.delay + delay})
        return self._event(el, "it never separates", event, delay, self.charges[i])

    def _event(self, el: ET.Element, otherwise: str, event: str, delay: float, charges: list[_Charge]) -> Ignition:
        """An OpenRocket event as ours. ``charges`` are the motors whose burnout or ejection charge it may wait for."""
        if event in ("launch", "never", "apogee"):
            return Ignition(event=event, delay=delay)
        if event in ("burnout", "ejection", "ejectioncharge"):
            ejection = event != "burnout"
            first = self._first(el, charges, ejection=ejection)
            if first is not None:
                return Ignition(event="burnout", after=first.mount, delay=delay + (first.delay if ejection else 0.0))
            problem = "waits for an ejection charge, but the motor there is plugged" if charges else "waits for a motor, but none burns there in this configuration"
        else:
            problem = f"waits for the event '{event}', which we cannot express"
        self._warn(el, f"{problem}, so {otherwise}")
        return Ignition(event="never")

    def _trigger(self, el: ET.Element, charges: list[_Charge]) -> RecoveryTrigger:
        """What opens a recovery device. ``charges`` are the motors that can blow it out."""
        settings = self._configured(el, "deploymentconfiguration")
        event, delay = _text(settings, "deployevent", "ejection"), self._number(settings, "deploydelay")
        match event:
            case "apogee" | "never":
                return RecoveryTrigger(event=event, delay=delay)
            case "altitude":
                return RecoveryTrigger(event="altitude", altitude=self._number(settings, "deployaltitude", 200.0), delay=delay)
            case "launch":
                return RecoveryTrigger(event="time", time=delay)
            case "ejection":
                first = self._first(el, charges, ejection=True)
                if first is not None:
                    return RecoveryTrigger(event="burnout", after=first.mount, delay=first.delay + delay)
                self._warn(el, f"waits for an ejection charge, but its stage has {'a plugged motor' if charges else 'no motor'}, so it never opens")
                return RecoveryTrigger(event="never")
            case "lowerstageseparation":
                self._warn(el, "opens when the stage below separates, which we cannot express; it opens at apogee instead")
            case _:
                self._warn(el, f"opens at the unknown event '{event}'; it opens at apogee instead")
        return RecoveryTrigger(event="apogee", delay=delay)

    # -- fields shared by many components --------------------------------------------------

    def _fold(self, el: ET.Element, frame: _Frame, x: float, aft_x: float, main: BodyComponent | FinSet, extras: list[Part]) -> list:
        """Apply the overrides on ``el`` to what it became: ``main`` and the ``extras`` split off from it.

        An override speaks for the whole component. With extras, ``main`` therefore takes their
        mass and their share of the CG, and they are dropped.
        """
        weight = self._weight(el, frame, x, aft_x)
        if not weight:
            return [main, *extras]
        if extras:
            on_body = main.type == "fin_set"
            built = build_geometry([Stage(name="alone", body=[frame.body.spec if on_body else main], parts=[main, *extras] if on_body else extras)])
            whole = combine_mass([i for i in built.items if not on_body or i.name != frame.body.name])
            weight = {"mass_override": round(whole.mass, 9), "cg_override": round(whole.cg[2] - built.stations[main.name][0], 9), **weight}
        return [main.model_copy(update=weight)]

    def _look(self, el: ET.Element) -> dict:
        paint = next((p for p in (el.find("appearance/paint"), el.find("color")) if p is not None), None)
        colour = None if paint is None else "#" + "".join(f"{min(max(int(self._attribute(paint, c)), 0), 255):02X}" for c in ("red", "green", "blue"))
        return {"color": colour, "comment": _text(el, "comment", "")}

    def _identity(self, el: ET.Element) -> dict:
        """Name, colour and comment; every call makes a new name, for components that become several parts."""
        return {"name": self._unique(_text(el, "name", el.tag)), **self._look(el)}

    def _attached(self, el: ET.Element, frame: _Frame, x: float, length: float) -> dict:
        return {**self._identity(el), "parent": frame.body.name, "placement": self._placement(el, x, length, frame)}

    def _weight(self, el: ET.Element, frame: _Frame, x: float, aft_x: float, *, share: int = 1) -> dict:
        """Overrides on or around ``el``, for one of the ``share`` parts that it turns into.

        The file measures a CG from the fore end ``x`` of the component, the schema from the
        aft end ``aft_x`` of the part.
        """
        mass = self._override_mass(el)
        return self._overrides(0.0 if frame.weightless else None if mass is None else mass / share, self._cg_x(el, x, frame), aft_x)

    def _override_mass(self, el: ET.Element) -> float | None:
        """Mass that replaces the computed one; OpenRocket takes a negative one as zero."""
        mass = self._optional(el, "overridemass")
        return None if mass is None else max(mass, 0.0)

    def _overrides(self, mass: float | None, cg_x: float | None, aft_x: float) -> dict:
        out = {} if mass is None else {"mass_override": mass}
        return out if cg_x is None else {**out, "cg_override": round(aft_x - cg_x, 9)}

    def _cg_x(self, el: ET.Element, x: float, frame: _Frame | None = None) -> float | None:
        """Overridden CG, m aft of the nose tip: one further out wins over that of ``el``, which starts at ``x``."""
        if frame is not None and frame.cg_x is not None:
            return frame.cg_x
        own = self._optional(el, "overridecg")
        return None if own is None else x + own

    def _inside(self, el: ET.Element, frame: _Frame, x: float, length: float, bore: Callable[[float], float], axes: list[tuple[float, float]]) -> _Frame:
        absorbed = self._optional(el, "overridemass") is not None and self._covers_children(el, "mass")
        cg_x = self._cg_x(el, x, frame) if self._covers_children(el, "cg") else frame.cg_x
        return _Frame(el, frame.body, x, length, bore, frame.charges, axes, frame.weightless or absorbed, cg_x)

    def _covers_children(self, el: ET.Element, what: str) -> bool:
        """Whether an override also stands for the components inside; files before 1.8 have one flag for all."""
        return _flag(el, f"overridesubcomponents{what}") if el.find(f"overridesubcomponents{what}") is not None else _flag(el, "overridesubcomponents")

    def _fore_x(self, el: ET.Element, length: float, frame: _Frame, default: str = "bottom") -> float:
        """Fore end of a component, m aft of the nose tip, from OpenRocket's position methods."""
        method, offset = self._position(el, default)
        slack = frame.length - length
        return {"absolute": offset, "top": frame.x + offset, "middle": frame.x + slack / 2 + offset, "bottom": frame.x + slack + offset,
                "after": frame.x + frame.length + offset}[method]

    def _position(self, el: ET.Element, default: str = "bottom") -> tuple[str, float]:
        for tag, attribute in (("axialoffset", "method"), ("position", "type")):  # the second until file version 1.8
            where = el.find(tag)
            if where is not None and where.get(attribute) in ("absolute", "top", "middle", "bottom", "after"):
                return where.get(attribute), self._number(el, tag)
        return default, 0.0

    def _placement(self, el: ET.Element, x: float, length: float, frame: _Frame) -> Placement:
        """The file's own anchor for a part directly in a body component, else measured from the aft end."""
        method, offset = self._position(el, "")
        anchor = {"top": "fore", "middle": "middle", "bottom": "aft"}.get(method)
        direct = (frame.x, frame.length) == (frame.body.x, frame.body.length)
        if anchor and direct and abs(self._fore_x(el, length, frame) - x) < 1e-12:
            return Placement(anchor=anchor, offset=0.0 - offset)
        return Placement(anchor="aft", offset=round(frame.body.aft_x - x - length, 9))

    def _centred(self, body: _Body, x: float) -> Placement:
        """Puts the middle of a part at ``x``, for parts whose length is a matter of definition."""
        return Placement(anchor="middle", offset=round(body.x + body.length / 2 - x, 9))

    def _packed(self, el: ET.Element, frame: _Frame) -> tuple[float, float]:
        """Length and radius of a mass component. An automatic radius fills the parent and keeps the stored volume."""
        length, radius = self._number(el, "packedlength", 0.025), self._size(el, "packedradius", 0.0125)
        if not _automatic(el, "packedradius"):
            return length, radius
        body = frame.body
        room = max(body.fore, body.aft) if frame.el.tag in ("nosecone", "transition") else frame.bore(frame.x)
        if room <= 0 or radius is None:
            return length, radius or room
        return round(length * (radius / room) ** 2, 9), round(room, 9)

    def _roll(self, el: ET.Element, default: float = 0.0) -> float:
        """Roll position in the file's sense, degrees."""
        tag = next((t for t in ("angleoffset", "rotation", "radialdirection") if el.find(t) is not None), None)
        return default if tag is None else self._number(el, tag)

    def _side(self, el: ET.Element) -> float:
        """Roll position of a launch lug or rail button, degrees from body +x."""
        return 0.0 - self._roll(el, 180.0)

    def _finish(self, el: ET.Element) -> Finish:
        name = _text(el, "finish", "normal")
        if name in INEXACT_FINISHES:
            self._warn(el, f"has the finish '{name}', imported with the nearest one we have ({INEXACT_FINISHES[name]})")
        return FINISHES.get(name, "regular_paint")

    def _material(self, el: ET.Element, tag: str = "material") -> tuple[MaterialRef, float]:
        """Material reference and its density: kg/m^3, or kg/m^2 for cloth and kg/m for cord."""
        node = el.find(tag)
        if node is None:
            return "cardboard", MATERIALS["cardboard"].density if tag == "material" else 0.0
        density = self._attribute(node, "density")
        name = re.sub(r"^\[material:(.*)\]$", r"\1", (node.text or "").strip()) or "unnamed"
        ours = next((MATERIALS[m] for word, m in MATERIAL_WORDS.items() if re.search(rf"\b({word})\b", name.lower())), None)
        if ours is not None and abs(ours.density - density) < 0.005 * density:
            return ours.name, ours.density
        stiffness = {} if ours is None else {"youngs_modulus": ours.youngs_modulus}
        return MaterialSpec(name=name, density=max(density, WEIGHTLESS), **stiffness), density

    # -- names, numbers, warnings ----------------------------------------------------------

    def _unique(self, name: str) -> str:
        """``name``, numbered if needed: parts refer to body components, and events to mounts, by name."""
        self._limit(len(self._names))
        return _numbered(name, self._names)

    def _limit(self, parts: int) -> None:
        """Stop a small file from describing a rocket that does not fit in memory."""
        if parts > MAX_PARTS:
            raise OrkError(f"{self.archive.path.name} expands to more than {MAX_PARTS} parts; refusing to import it")

    def _warn(self, el: ET.Element, message: str) -> None:
        self.warnings[f"{_text(el, 'name', el.tag)} {message}"] = None

    def _number(self, el: ET.Element, tag: str, default: float = 0.0) -> float:
        text = _text(el, tag)
        return default if text is None else self._parse(el, tag, text, default)

    def _copies(self, el: ET.Element, default: float = 1) -> int:
        """Instance count of a component."""
        n = int(self._number(el, "instancecount", default))
        if n > MAX_COPIES:
            raise OrkError(f"{_text(el, 'name', el.tag)} in {self.archive.path.name} has {n} copies; refusing to import more than {MAX_COPIES}")
        return max(n, 1)

    def _attribute(self, el: ET.Element, key: str) -> float:
        return self._parse(el, key, el.get(key, "0"), 0.0)

    def _optional(self, el: ET.Element, tag: str) -> float | None:
        return None if _text(el, tag) is None else self._number(el, tag)

    def _size(self, el: ET.Element, tag: str, default: float | None = None) -> float | None:
        """A size that may be ``auto`` or ``auto 0.0127``; None when the file does not say what it came to."""
        text = _text(el, tag)
        if text is None:
            return default
        text = text.removeprefix("auto").strip()
        return self._parse(el, tag, text, default) if text else None

    def _parse(self, el: ET.Element, what: str, text: str, default):
        """A number that makes sense, rounded to a nanometre so that 0.10159999999999998 reads 0.1016."""
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if abs(value) <= MAX_NUMBER:
            return round(value, 9)
        self._warn(el, f"has an unusable {what} ({text!r}); using {default}")
        return default


def _airframe_mass(stage: Stage) -> MassItem:
    """Mass and CG of a stack without motors, stations from its aft end."""
    return build_geometry([stage]).airframe


def _equivalent_cylinder(body: MassItem) -> dict[str, float]:
    """Length and diameter of the uniform cylinder with the same inertia, which is all a mass part can be."""
    if body.mass <= 0:
        return {"length": 0.0, "diameter": 0.0}
    transverse, axial = 0.5 * (body.inertia[0, 0] + body.inertia[1, 1]) / body.mass, body.inertia[2, 2] / body.mass
    return {"length": round(math.sqrt(max(12 * transverse - 6 * axial, 0.0)), 9), "diameter": round(math.sqrt(8 * axial), 9)}


def _numbered(name: str, taken: dict[str, int]) -> str:
    """``name``, with a number appended if it is ``taken``: a record of names and the last number each was given."""
    unique = name
    while unique in taken:
        taken[name] += 1
        unique = f"{name} {taken[name]}"
    taken[unique] = 1
    return unique


def _count(n: int, thing: str) -> str:
    return f"{n} {thing}{'s' * (n != 1)}"


def _problem(e: ValueError) -> str:
    """The first complaint of a validation error in one line, or the message of any other."""
    if not isinstance(e, ValidationError):
        return str(e)
    first = e.errors()[0]
    return f"{'.'.join(map(str, first['loc']))}: {first['msg'][0].lower()}{first['msg'][1:]}"
