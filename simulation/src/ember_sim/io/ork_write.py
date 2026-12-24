"""Write a vehicle as an OpenRocket design (``.ork``), the opposite of ``io.ork``.

    left_out = save_ork(spec, "rocket.ork", environment=environment, launch=launch)

The file is XML in a zip, in the format of OpenRocket 24.12, which later releases open too. Its
x axis points aft from the nose tip and roll angles run the other way round, so Ember's body axes
``(x, y)`` are ``(y, -z)`` there.

  * A measured airframe becomes an override of mass and CG on the whole stage.
  * Every motor brings its thrust curve along, with the nozzle exit that Ember flies it with, so that
    both programs burn the same motor. OpenRocket before 26.11 looks for neither: it takes a motor of the
    same maker and designation from its own database, and remarks when it opens the file that the curve
    differs and that it does not know the nozzle.
  * Every motor sits in an inner tube: the vehicle's own motor tube if one fits, else a weightless
    one made for it.
  * Site, weather and rail become a simulation that is ready to run. Its aerodynamics are those of
    OpenRocket; databases and options of Ember's own model are not written.

What else OpenRocket has no counterpart for is left out and described in the returned list.
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..core.constants import G0
from ..environment import build_environment, profile_table
from ..geometry.build import BuiltGeometry, build_geometry, component_names
from ..geometry.fins import fin_outline
from ..geometry.model import MassItem
from ..geometry.parts import rail_side, streamer_cd
from ..propulsion import MotorData, resolve_motor
from ..spec.environment import EnvironmentSpec, LaunchSpec
from ..spec.materials import Finish, MaterialRef, resolve_material
from ..spec.vehicle import BodyComponent, FinSet, Ignition, InnerTube, MotorMount, Parachute, Part, Protuberance, RailButtons, Stage, Streamer, VehicleSpec

FILE_VERSION = "1.10"

FINISHES: dict[Finish, str] = {
    "mirror": "mirror", "polished": "polished", "optimum_paint": "optimum", "smooth_paint": "smooth", "regular_paint": "normal",
    "unfinished": "unfinished", "printed_fdm": "roughunfinished", "rough": "rough",
}
MASS_TYPES = {"avionics": "flightcomputer", "battery": "battery", "payload": "payload", "recovery": "recoveryhardware"}
ANCHORS = {"fore": "top", "middle": "middle", "aft": "bottom"}
# What OpenRocket calls the events it can wait for. "Time" counts from the launch.
IGNITIONS = {"launch": "launch", "time": "launch", "burnout": "burnout", "never": "never"}
SEPARATIONS = IGNITIONS | {"apogee": "apogee", "altitude": "altitudedescending"}

CLOTH, CORD = 0.067, 0.0018             # kg/m^2 of ripstop nylon and kg/m of line; for display, the weight of a chute is given
WIND_HEIGHTS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0, 300.0, 600.0)     # m, between which a boundary layer is close to linear
STEEPEST_TILT = 60.0                    # degrees from the vertical that OpenRocket allows a rail
LARGEST_HAACK = 1.0 / 3.0               # shape parameter that OpenRocket allows a Haack nose or transition
NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")    # characters that no XML file may contain


def save_ork(
    spec: VehicleSpec, path: str | Path, *, environment: EnvironmentSpec | None = None, launch: LaunchSpec | None = None, base_dir: Path | None = None,
) -> list[str]:
    """Write ``spec`` to ``path``.

    Args:
        environment, launch: with either of them the file gets a simulation of this launch.
        base_dir: folder that relative motor files in the vehicle start from.

    Returns:
        One sentence for everything that OpenRocket will not know or will do differently.

    Raises:
        ValueError: the shape comes from a CAD model.
    """
    cad = [repr(s.name) for s in spec.stages if s.cad is not None]
    if cad:
        raise ValueError(f"OpenRocket has no CAD bodies; describe {', '.join(cad)} with body components to export it")
    built = build_geometry(spec.stages, base_dir=base_dir)
    configuration = str(uuid.uuid5(uuid.NAMESPACE_OID, spec.name))      # any id will do; this one is the same in every export
    lost: list[str] = []
    engines: dict[str, ET.Element] = {}

    root = ET.Element("openrocket", version=FILE_VERSION, creator="Ember")
    stages = _rocket(root, spec, configuration)
    for i in range(len(spec.stages)):
        _StageWriter(spec.stages, i, built, configuration, base_dir, engines, lost).write(stages)
    if spec.airbrakes is not None:
        lost.append("the airbrakes are left out")
    if spec.reaction_wheel is not None:
        lost.append("the reaction wheel is left out")
    if environment is not None or launch is not None:
        _simulation(root, configuration, environment or EnvironmentSpec(), launch or LaunchSpec(), lost)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, document in {"rocket.ork": root, **{f"thrustcurves/{digest}.rse": engine for digest, engine in engines.items()}}.items():
            ET.indent(document)
            z.writestr(name, ET.tostring(document, encoding="utf-8", xml_declaration=True))
    return list(dict.fromkeys(lost))


def _add(parent: ET.Element, tag: str, value: str | float | bool | None = None, **attributes: str) -> ET.Element:
    """Append an element holding ``value``, spelled as OpenRocket reads it."""
    el = ET.SubElement(parent, tag, attributes)
    if value is not None:
        el.text = str(value).lower() if isinstance(value, bool) else NOT_XML.sub("", value) if isinstance(value, str) else _number(value)
    return el


def _number(value: float) -> str:
    return f"{value + 0.0:.10g}"        # the sum turns -0.0 into 0.0


def _rocket(root: ET.Element, spec: VehicleSpec, configuration: str) -> ET.Element:
    """The head of the design; returns the element for its stages."""
    rocket = _add(root, "rocket")
    _add(rocket, "name", spec.name)
    if spec.description:
        _add(rocket, "comment", spec.description)
    chosen = _add(rocket, "motorconfiguration", configid=configuration, default="true")
    for i in range(len(spec.stages)):
        _add(chosen, "stage", number=str(i), active="true")
    _add(rocket, "referencetype", "maximum")
    return _add(rocket, "subcomponents")


# --- one stage ----------------------------------------------------------------------------


class _StageWriter:
    """Writes stage ``i`` of ``stages``. Stations count from the tail of the whole rocket, as in ``built``."""

    def __init__(self, stages: Sequence[Stage], i: int, built: BuiltGeometry, configuration: str, base_dir: Path | None, engines: dict[str, ET.Element], lost: list[str]):
        self.stages, self.i, self.stage = stages, i, stages[i]
        self.all_names = component_names(stages)
        self.built, self.configuration, self.base_dir = built, configuration, base_dir
        self.engines, self.lost = engines, lost         # of the whole rocket: engine files by checksum, and what is left out
        self.charges = self._ejection_charges()
        self.free_tubes: dict[str, ET.Element] = {}     # inner tubes that hold no motor yet

    def write(self, stages: ET.Element) -> None:
        stage, body = self.stage, {c.name: c for c in self.stage.body}
        el = _add(stages, "stage")
        _add(el, "name", stage.name)
        self._measured(el)
        if self.i > 0:
            self._separation(el)
        inside = _add(el, "subcomponents")
        holders = {c.name: self._body(inside, c) for c in stage.body}
        for part in stage.parts:
            parent = part.parent or stage.body[-1].name
            self._part(holders[parent], part, body[parent])
        for mount in stage.motors:
            self._motors(holders[stage.body[-1].name], mount)

    def span(self, component: BodyComponent | Part) -> tuple[float, float]:
        """Stations of the aft and the fore end."""
        return self.built.stations[self._unique(component)]

    def _unique(self, component: BodyComponent | Part) -> str:
        """The name that ``built`` has for a component of this stage."""
        return self.all_names[self.i][component.name]

    def _item(self, component: BodyComponent | Part) -> MassItem:
        """Mass properties that ``built`` has for a component of this stage."""
        return next(item for item in self.built.items if item.name == self._unique(component))

    def _measured(self, el: ET.Element) -> None:
        name, m = self.stage.name, self.stage.measured
        if m is None:
            return
        length = sum(c.length for c in self.stage.body)
        _override(el, m.mass, length - m.cg[2], contents=True)
        if math.hypot(*m.cg[:2]) > 1e-6 or any(m.products):
            self.lost.append(f"the measured CG of {name!r} off the centreline and its products of inertia are left out")
        if m.inertia is not None:
            self.lost.append(f"the measured inertia of {name!r} is left out; OpenRocket works it out from the components")

    # -- body --------------------------------------------------------------------------------

    def _body(self, parent: ET.Element, c: BodyComponent) -> ET.Element:
        """An external component; returns the element for its parts."""
        el = _add(parent, {"nose_cone": "nosecone", "body_tube": "bodytube", "transition": "transition"}[c.type])
        fore, weight = self.span(c)[1], {}
        if c.type == "nose_cone" and c.tip_radius > 0:
            item = self._item(c)
            weight = {"mass": item.mass, "cg": fore - item.cg[2]}
            self.lost.append(f"the tip of {c.name!r} is pointed instead of rounded; its mass and CG are those of the rounded one")
        self._identity(el, c, fore, **weight)
        _add(el, "length", c.length)
        _add(el, "thickness", "filled" if c.wall_thickness is None else c.wall_thickness)
        match c.type:
            case "body_tube":
                _add(el, "radius", c.diameter / 2)
            case "nose_cone":
                self._profile(el, c)
                _add(el, "aftradius", c.diameter / 2)
                if c.shoulder_length > 0:
                    _add(el, "aftshoulderradius", c.shoulder_diameter / 2)
                    _add(el, "aftshoulderlength", c.shoulder_length)
                    _add(el, "aftshoulderthickness", c.shoulder_wall_thickness or c.wall_thickness or c.shoulder_diameter / 2)
                    _add(el, "aftshouldercapped", False)
            case "transition":
                self._profile(el, c)
                # These two families stand on the smaller radius here; OpenRocket calls that "not clipped".
                _add(el, "shapeclipped", c.shape not in ("ogive", "parabolic") or c.shape_param in (None, 1.0))
                _add(el, "foreradius", c.fore_diameter / 2)
                _add(el, "aftradius", c.aft_diameter / 2)
        return _add(el, "subcomponents")

    def _profile(self, el: ET.Element, c: BodyComponent) -> None:
        _add(el, "shape", "ellipsoid" if c.shape == "elliptical" else c.shape)
        if c.shape_param is not None and c.shape not in ("conical", "elliptical"):
            largest = LARGEST_HAACK if c.shape == "haack" else 1.0
            _add(el, "shapeparameter", min(c.shape_param, largest))
            if c.shape_param > largest + 1e-3:
                self.lost.append(f"the Haack parameter of {c.name!r} is {largest:.3f} instead of {c.shape_param:g}, the most that OpenRocket allows")

    # -- parts -------------------------------------------------------------------------------

    def _part(self, holder: ET.Element, part: Part, parent: BodyComponent) -> None:
        match part.type:
            case "fin_set":
                self._fins(holder, part, parent)
            case "launch_lug" | "rail_buttons" | "protuberance" if parent.type != "body_tube":
                self.lost.append(f"{part.name!r} is left out: OpenRocket has such parts only on tubes, not on {parent.name!r}")
            case "launch_lug":
                el = self._start(holder, "launchlug", part, parent, length=part.length)
                self._row(el, part.count, part.spacing or part.length)
                _roll(el, self._side(part.angle_deg))
                _add(el, "radius", part.diameter / 2)
                _add(el, "length", part.length)
                _add(el, "thickness", part.wall_thickness)
            case "rail_buttons":
                el = self._button(holder, part, parent, part.diameter, part.height, centre=self.span(part)[1] - part.diameter / 2)
                self._row(el, 2, part.spacing)
                _roll(el, self._side(part.angle_deg))
            case "protuberance":    # a button with a drag of its own
                width = math.sqrt(part.frontal_area)
                el = self._button(holder, part, parent, width, width, centre=sum(self.span(part)) / 2)
                _roll(el, part.angle_deg)
                _add(el, "overridecd", part.cd * part.frontal_area / self.built.geometry.ref_area)
                _add(el, "overridesubcomponentscd", False)
            case "inner_tube":
                el = self.free_tubes[part.name] = self._start(holder, "innertube", part, parent)
                _add(el, "length", part.length)
                _add(el, "outerradius", part.diameter / 2)
                _add(el, "thickness", part.wall_thickness)
            case "bulkhead":
                el = self._start(holder, "centeringring" if part.inner_diameter > 0 else "bulkhead", part, parent, length=part.thickness)
                self._row(el, part.count, part.spacing)
                _add(el, "length", part.thickness)
                _add(el, "outerradius", part.diameter / 2)
                if part.inner_diameter > 0:
                    _add(el, "innerradius", part.inner_diameter / 2)
            case "mass":
                el = self._start(holder, "masscomponent", part, parent)
                _envelope(el, part.length, part.diameter)
                _beside_axis(el, *part.offset_xy)
                _add(el, "mass", part.mass)
                _add(el, "masscomponenttype", MASS_TYPES.get(part.kind, "masscomponent"))
            case "parachute":
                self._parachute(holder, part, parent)
            case "streamer":
                self._streamer(holder, part, parent)

    def _start(self, holder: ET.Element, tag: str, part: Part, parent: BodyComponent, *, fore: float | None = None, length: float | None = None,
               mass: float | None = None) -> ET.Element:
        """What every attached component begins with.

        ``fore`` and ``length`` are those of the first of several copies, and by OpenRocket's
        definition of the component. ``mass`` is for what OpenRocket would weigh differently.
        """
        aft, front = self.span(part)
        fore, length = front if fore is None else fore, front - aft if length is None else length
        el = _add(holder, tag)
        self._identity(el, part, fore, mass)
        _place(el, ANCHORS[part.placement.anchor], fore, length, self.span(parent))
        return el

    def _identity(self, el: ET.Element, c: BodyComponent | Part, fore: float, mass: float | None = None, cg: float | None = None) -> None:
        """Name, weight and surface. OpenRocket measures the CG from ``fore``; ``mass`` and ``cg`` are for what it would work out differently."""
        _add(el, "name", c.name)
        if c.color:
            red, green, blue = (str(int(c.color.lstrip("#")[i : i + 2], 16)) for i in (0, 2, 4))
            _add(_add(el, "appearance"), "paint", red=red, green=green, blue=blue, alpha="255")
        if c.comment:
            _add(el, "comment", c.comment)
        cg = cg if c.cg_override is None else fore - (self.span(c)[0] + c.cg_override)
        _override(el, mass if c.mass_override is None else c.mass_override, cg)
        if hasattr(c, "finish"):
            _add(el, "finish", FINISHES[c.finish])
        if hasattr(c, "material"):
            _material(el, c.material)

    def _side(self, angle_deg: float | None) -> float:
        """Roll position of lugs and buttons, degrees."""
        return math.degrees(rail_side(self.stage)) if angle_deg is None else angle_deg

    @staticmethod
    def _row(el: ET.Element, count: int, spacing: float) -> None:
        _add(el, "instancecount", count)
        _add(el, "instanceseparation", spacing)

    def _button(self, holder: ET.Element, part: RailButtons | Protuberance, parent: BodyComponent, diameter: float, height: float, centre: float) -> ET.Element:
        """A rail button, which has its position at its centre and no length."""
        el = self._start(holder, "railbutton", part, parent, fore=centre, length=0.0, mass=part.mass)
        for tag, value in (("outerdiameter", diameter), ("innerdiameter", 0.8 * diameter), ("height", height), ("baseheight", 0.2 * height),
                           ("flangeheight", 0.2 * height)):
            _add(el, tag, value)
        return el

    def _fins(self, holder: ET.Element, part: FinSet, parent: BodyComponent) -> None:
        aft, fore = self.span(part)
        # OpenRocket takes every airfoil for 0.85 of a plate. Only drawn fins may stand on a nose or a tail cone.
        mass = None if part.section in ("square", "rounded") else self._item(part).mass
        drawn = part.shape == "freeform" or parent.type != "body_tube"
        el = self._start(holder, "freeformfinset" if drawn else "trapezoidfinset" if part.shape == "trapezoidal" else "ellipticalfinset", part, parent, mass=mass)
        _add(el, "instancecount", part.count)
        _roll(el, part.rotation_deg)
        _add(el, "thickness", part.thickness)
        _add(el, "crosssection", "airfoil" if part.section == "double_wedge" else part.section)
        _add(el, "cant", part.cant_deg)
        if drawn:
            outline = fin_outline(part)
            radius = self.built.geometry.radius(np.array([fore, max(aft, 0.0)]) + np.array([-1.0, 1.0]) * 1e-6 * (fore - aft))
            outline[-1, 1] = radius[1] - radius[0]      # the trailing edge ends on the body
            points = _add(el, "finpoints")
            for x, y in outline:
                _add(points, "point", x=_number(x), y=_number(y))
        else:
            _add(el, "rootchord", part.root_chord)
            if part.shape == "trapezoidal":
                _add(el, "tipchord", part.tip_chord)
                _add(el, "sweeplength", part.sweep)
            _add(el, "height", part.span)
        if part.section == "double_wedge":
            self.lost.append(f"{part.name!r} has a double-wedge section, written as an airfoil")
        if part.control is not None:
            self.lost.append(f"{part.name!r} does not move")

    def _parachute(self, holder: ET.Element, part: Parachute, parent: BodyComponent) -> None:
        el = self._start(holder, "parachute", part, parent, mass=part.mass)
        _envelope(el, part.packed_length, part.packed_diameter)
        _add(el, "cd", part.cd * (1.0 - (part.spill_hole / part.diameter) ** 2))        # there are no spill holes
        _add(el, "material", "Ripstop nylon", type="surface", density=_number(CLOTH))
        self._deployment(el, part)
        _add(el, "diameter", part.diameter)
        _add(el, "linecount", 6)
        _add(el, "linelength", part.line_length)
        _add(el, "linematerial", "Nylon cord", type="line", density=_number(CORD))

    def _streamer(self, holder: ET.Element, part: Streamer, parent: BodyComponent) -> None:
        el = self._start(holder, "streamer", part, parent, mass=part.mass)
        weight = part.mass / (part.length * part.width)
        _envelope(el, part.width, 0.5 * part.width)
        _add(el, "cd", part.cd or streamer_cd(part.length, weight))
        _add(el, "material", "Streamer", type="surface", density=_number(max(weight, 1e-3)))
        self._deployment(el, part)
        _add(el, "striplength", part.length)
        _add(el, "stripwidth", part.width)

    # -- motors ------------------------------------------------------------------------------

    def _motors(self, holder: ET.Element, mount: MotorMount) -> None:
        motor = resolve_motor(mount.motor, self.base_dir)
        if not motor.designation:       # by which readers of these files tell a motor from an empty mount
            motor = replace(motor, designation="unnamed")
        aft = self.built.stage_offsets[self.i] + mount.station
        event = self._event(f"the ignition of {mount.name!r}", mount.ignition, IGNITIONS, self.i + 1)
        if (tube := self._tube_around(mount, motor, aft)) is not None:
            self._mounted(self.free_tubes.pop(tube.name), mount, motor, event, overhang=self.span(tube)[0] - aft)
        else:
            for k, (x, y) in enumerate(mount.positions, start=1):
                name = f"{mount.name} tube" + (f" {k}" if len(mount.positions) > 1 else "")
                self._mounted(self._made_tube(holder, name, motor, aft, x, y), mount, motor, event, overhang=0.0)
        if mount.gimbal is not None:
            self.lost.append(f"the motor in {mount.name!r} does not swing, so nothing steers the rocket")
        if mount.cant_deg:
            self.lost.append(f"the motors in {mount.name!r} are not canted")
        if not isinstance(mount.motor, str):
            self.lost.append(f"OpenRocket before 26.11 does not read the thrust curve of '{motor.name}' from this file; put it as .eng or .rse file into its "
                             "folder for user-defined thrust curves")

    def _tube_around(self, mount: MotorMount, motor: MotorData, aft: float) -> InnerTube | None:
        """The tightest free tube of the vehicle that holds a single motor on the centreline."""
        if mount.positions != [(0.0, 0.0)]:
            return None
        middle = aft + motor.length / 2
        fitting = [p for p in self.stage.parts if p.name in self.free_tubes and p.diameter - 2 * p.wall_thickness >= motor.diameter - 1e-4
                   and self.span(p)[0] <= middle <= self.span(p)[1]]
        return min(fitting, key=lambda p: p.diameter, default=None)

    def _made_tube(self, holder: ET.Element, name: str, motor: MotorData, aft: float, x: float, y: float) -> ET.Element:
        el = _add(holder, "innertube")
        _add(el, "name", name)
        _override(el, 0.0)
        _material(el, "cardboard")
        _place(el, "bottom", aft + motor.length, motor.length, self.span(self.stage.body[-1]))
        _beside_axis(el, x, y)
        _add(el, "length", motor.length)
        _add(el, "outerradius", motor.diameter / 2 + 5e-4)
        _add(el, "thickness", 5e-4)
        return el

    def _mounted(self, tube: ET.Element, mount: MotorMount, motor: MotorData, event: tuple[str, float], overhang: float) -> None:
        el = _add(tube, "motormount")
        _add(el, "ignitionevent", event[0])
        _add(el, "ignitiondelay", event[1])
        _add(el, "overhang", overhang)
        digest, engine = _engine(motor)
        self.engines[digest] = engine
        m = _add(el, "motor", configid=self.configuration)
        _add(m, "digest", digest)
        _add(m, "manufacturer", motor.manufacturer)
        _add(m, "designation", motor.designation)
        _add(m, "diameter", motor.diameter)
        _add(m, "length", motor.length)
        _add(m, "delay", self.charges.get(mount.name, "none"))
        _add(m, "nozzleexitdiameter", mount.nozzle_exit_diameter or motor.exit_diameter)

    # -- events ------------------------------------------------------------------------------

    def _separation(self, el: ET.Element) -> None:
        on = self.stage.separation
        event, delay = self._event(f"the separation of {self.stage.name!r}", on, SEPARATIONS, self.i)
        _add(el, "separationevent", event)
        _add(el, "separationdelay", delay)
        _add(el, "separationaltitude", on.altitude)

    def _event(self, what: str, on: Ignition, known: Mapping[str, str], stage: int) -> tuple[str, float]:
        """OpenRocket's name for an event and the delay after it. ``stage`` is the one whose burnouts it would notice."""
        if on.event not in known:
            self.lost.append(f"{what} never comes: it waits for the event {on.event!r}, which OpenRocket does not offer")
            return "never", 0.0
        if on.event == "burnout":
            noticed, wanted = ([m.ignition.delay + resolve_motor(m.motor, self.base_dir).burn_time for m in self._mounts(stage, after)] for after in (None, on.after))
            where = "in the stage itself" if stage == self.i else "in the stage below"
            if not noticed:
                self.lost.append(f"{what} never comes: OpenRocket waits for a burnout {where}, where there is no motor")
            elif not wanted or max(wanted) > min(noticed):
                self.lost.append(f"{what} follows the first burnout {where}; OpenRocket cannot wait for another one")
        return known[on.event], on.delay

    def _mounts(self, stage: int, called: str | None = None) -> list[MotorMount]:
        """The mounts of a stage that a trigger means by this name, all of them if it is blank."""
        return [m for s in self.stages[stage : stage + 1] for m in s.motors if not called or called in (m.name, self.all_names[stage][m.name])]

    def _ejection_charges(self) -> dict[str, float]:
        """By motor mount, the time from burnout to the ejection charge, which is that of the first device waiting for it."""
        out: dict[str, float] = {}
        for part in self.stage.parts:
            if part.type in ("parachute", "streamer") and part.trigger.event == "burnout":
                for mount in self._mounts(self.i, part.trigger.after):
                    out[mount.name] = min(out.get(mount.name, math.inf), part.trigger.delay)
        return out

    def _deployment(self, el: ET.Element, part: Parachute | Streamer) -> None:
        t = part.trigger
        event, delay = t.event, t.delay
        if t.event == "time":
            event, delay = "launch", t.time + t.delay
        elif t.event == "burnout":
            charges = [self.charges[m.name] for m in self._mounts(self.i, t.after)]
            event, delay = "ejection", t.delay - min(charges, default=0.0)
            if not charges:
                self.lost.append(f"{part.name!r} never opens: it waits for a motor of another stage, and OpenRocket knows only the ejection charge of its own")
            elif len(charges) < len(self.charges):
                self.lost.append(f"{part.name!r} opens with the first ejection charge of its stage, whichever motor it is from")
        _add(el, "deployevent", event)
        _add(el, "deployaltitude", t.altitude)
        _add(el, "deploydelay", delay)


# --- thrust curves ------------------------------------------------------------------------


def _engine(motor: MotorData) -> tuple[str, ET.Element]:
    """The motor as a RockSim engine file, and the checksum by which a design refers to it.

    OpenRocket reads the file, works out the checksum again and takes the motor only if it is the same. It counts in
    milliseconds, tenths of a gram, millimetres from the front end and millinewtons, so the file is rounded to these.
    """
    samples = np.round(1e3 * motor.time, 6)
    time = np.unique([np.floor(samples), np.ceil(samples)])     # on both sides of each, so that a jump of the thrust stays one
    thrust, left, grain_cg = (np.interp(time, samples, values) for values in (motor.thrust, motor.prop_mass, motor.prop_cg))
    mass = motor.case_mass + left
    cg = np.divide(motor.case_mass * motor.case_cg + left * grain_cg, mass, out=np.full(len(mass), motor.case_cg), where=mass > 0.0)
    counts = {0: time, 2: 1e4 * mass, 4: 1e3 * (motor.length - cg), 5: 1e3 * thrust}        # by OpenRocket's number for each kind of data
    counts = {kind: np.round(values).astype(int) for kind, values in counts.items()}
    checksum = hashlib.md5(b"".join(np.array([kind, len(values), *values], ">i4").tobytes() for kind, values in counts.items()), usedforsecurity=False)

    root = ET.Element("engine-database")
    engine = _add(_add(root, "engine-list"), "engine", **{
        "mfg": NOT_XML.sub("", motor.manufacturer), "code": NOT_XML.sub("", motor.designation), "Type": "unknown", "delays": "P",
        "dia": _number(1e3 * motor.diameter), "len": _number(1e3 * motor.length), "initWt": _number(1e3 * motor.total_mass), "propWt": _number(1e3 * motor.propellant_mass),
        "auto-calc-mass": "0", "auto-calc-cg": "0"})
    data = _add(engine, "data")
    for t, m, x, f in zip(*counts.values()):
        _add(data, "eng-data", t=_number(t / 1e3), f=_number(f / 1e3), m=_number(m / 10), cg=str(x))
    return checksum.hexdigest(), root


# --- fields shared by many components -----------------------------------------------------


def _place(el: ET.Element, method: str, fore: float, length: float, parent: tuple[float, float]) -> None:
    """Offset of an edge from the same edge of the parent, positive toward the tail."""
    from_top = parent[1] - fore
    slack = parent[1] - parent[0] - length
    _add(el, "axialoffset", {"top": from_top, "middle": from_top - slack / 2, "bottom": from_top - slack}[method], method=method)


def _override(el: ET.Element, mass: float | None = None, cg_from_fore: float | None = None, *, contents: bool = False) -> None:
    """Weighed values. With ``contents`` they include everything inside."""
    if mass is not None:
        _add(el, "overridemass", mass)
        _add(el, "overridesubcomponentsmass", contents)
    if cg_from_fore is not None:
        _add(el, "overridecg", cg_from_fore)
        _add(el, "overridesubcomponentscg", contents)


def _material(el: ET.Element, ref: MaterialRef) -> None:
    m = resolve_material(ref)
    _add(el, "material", m.name.replace("_", " "), type="bulk", density=_number(m.density))


def _roll(el: ET.Element, angle_deg: float) -> None:
    _add(el, "angleoffset", -angle_deg, method="relative")


def _beside_axis(el: ET.Element, x: float, y: float) -> None:
    _add(el, "radialposition", math.hypot(x, y))
    _add(el, "radialdirection", math.degrees(math.atan2(0.0 - y, x)))


def _envelope(el: ET.Element, length: float, diameter: float) -> None:
    _add(el, "packedlength", length)
    _add(el, "packedradius", diameter / 2)


# --- launch -------------------------------------------------------------------------------


def _simulation(root: ET.Element, configuration: str, environment: EnvironmentSpec, launch: LaunchSpec, lost: list[str]) -> None:
    if launch.mode == "free":
        lost.append("the launch is left out: OpenRocket cannot start in mid-air")
        return
    site, tilt = environment.site, 90.0 - launch.elevation_deg
    el = _add(_add(root, "simulations"), "simulation", status="notsimulated")
    _add(el, "name", site.name)
    _add(el, "simulator", "RK4Simulator")
    _add(el, "calculator", "BarrowmanCalculator")
    c = _add(el, "conditions")
    _add(c, "configid", configuration)
    _add(c, "launchrodlength", launch.rail_length if launch.mode == "rail" else 0.0)      # it, too, means the way that the rocket travels
    _add(c, "launchrodangle", min(tilt, STEEPEST_TILT))
    _add(c, "launchroddirection", launch.azimuth_deg)
    _add(c, "launchintowind", False)
    _wind(c, environment)
    _add(c, "launchaltitude", site.elevation)
    _add(c, "launchlatitude", site.latitude_deg)
    _add(c, "launchlongitude", site.longitude_deg)
    _add(c, "geodeticmethod", "wgs84" if environment.earth_rotation else "flat")
    _air(c, environment)
    if environment.gravity == "constant":
        _add(_add(c, "gravity", model="constant"), "value", G0)
    _add(c, "timestep", 0.05)
    for sentence, applies in (
        ("OpenRocket continues the temperature at the site in a straight line to -56.5 C at 11 km, instead of following the sounding",
         environment.atmosphere.model == "profile"),
        ("discrete gusts are left out", bool(environment.gusts)),
        (f"the rail leans by {STEEPEST_TILT:.0f} degrees, the most that OpenRocket allows", tilt > STEEPEST_TILT),
        ("the friction of the rail is left out", launch.rail_friction > 0.0),
        ("the roll angle on the rail is left out", launch.roll_deg != 0.0),
        ("heights count from the tail of the rocket on the pad, not from the ground", launch.height > 0.0),
    ):
        if applies:
            lost.append(sentence)


def _air(c: ET.Element, environment: EnvironmentSpec) -> None:
    if environment.atmosphere.model == "standard":
        _add(c, "atmosphere", model="isa")
        return
    ground = profile_table(build_environment(environment), np.zeros(1))
    el = _add(c, "atmosphere", model="extendedisa")
    _add(el, "basetemperature", float(ground["temperature"][0]))
    _add(el, "basepressure", float(ground["pressure"][0]))


def _wind(c: ET.Element, environment: EnvironmentSpec) -> None:
    air = profile_table(build_environment(environment.model_copy(update={"gusts": []})), _wind_heights(environment))
    levels: list[dict[str, Any]] = [
        {"speed": speed, "direction": math.radians(direction) if speed > 0.0 else 0.0, "standarddeviation": deviation}
        for speed, direction, deviation in zip(air["wind_speed"], air["wind_from_deg"], air.get("gust_sigma_horizontal", np.zeros_like(air["height"])))
    ]
    if len(levels) == 1:
        el = _add(c, "wind", model="average")
        for tag, value in levels[0].items():
            _add(el, tag, float(value))
        _add(c, "windmodeltype", "Average")
        return
    el = _add(c, "wind", model="multilevel", altituderef="agl")
    for height, level in zip(air["height"], levels):
        _add(el, "windlevel", altitude=_number(height), **{k: f"{v:.6g}" for k, v in level.items()})
    _add(c, "windmodeltype", "MultiLevel")


def _wind_heights(environment: EnvironmentSpec) -> np.ndarray:
    """Heights above the site, m, between which OpenRocket may interpolate the wind; a single one if it is the same everywhere."""
    wind = environment.wind
    if wind.model in ("none", "constant"):
        return np.array([wind.reference_height])
    if wind.model == "profile":
        heights = np.array([level.altitude for level in environment.atmosphere.profile]) - environment.site.elevation
        return np.append(0.0, heights[heights > 0.0])
    return np.append([h for h in WIND_HEIGHTS if h < wind.gradient_height], wind.gradient_height)
