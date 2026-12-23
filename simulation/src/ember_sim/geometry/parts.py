"""Attached parts other than fins: extent, mass, and what they add to drag and recovery.

Every such part is modelled as a few cylinders parallel to the body axis. The same cylinders
give its mass properties and its picture in the viewer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..spec.materials import resolve_material
from ..spec.vehicle import Parachute, Part, Stage, Streamer
from .massprops import cylinder, tube_mass
from .model import DragItem, MassItem, RecoveryItem


@dataclass(frozen=True)
class Cylinder:
    mass: float                             # kg
    z: float                                # aft end, m
    length: float
    diameter: float
    bore: float = 0.0
    xy: tuple[float, float] = (0.0, 0.0)    # of its axis, m

    def item(self, name: str) -> MassItem:
        return cylinder(name, self.mass, self.z, self.length, self.diameter, self.bore, self.xy)


def bore(diameter: float, wall: float | None) -> float:
    """Inner diameter of a tube; ``None``, or a wall thicker than the radius, leaves no hole."""
    return 0.0 if wall is None else max(diameter - 2.0 * wall, 0.0)


def axial_length(part: Part) -> float:
    """Extent along the axis that ``placement`` refers to."""
    match part.type:
        case "launch_lug":
            return (part.count - 1) * (part.spacing or part.length) + part.length
        case "rail_buttons":
            return part.spacing + part.diameter
        case "bulkhead":
            return (part.count - 1) * part.spacing + part.thickness
        case "parachute":
            return part.packed_length
        case "streamer":
            return part.width  # rolled up
        case _:
            return part.length


def cylinders(part: Part, z: float, skin: float, side: float) -> list[Cylinder]:
    """The part with its aft end at ``z``.

    Parts on the outside stand on the body radius ``skin``, at the roll angle ``side`` (rad, see
    :func:`rail_side`) unless they have one of their own.
    """

    def on_skin(height: float, angle: float) -> tuple[float, float]:
        distance = skin + 0.5 * height
        return distance * math.cos(angle), distance * math.sin(angle)

    match part.type:
        case "launch_lug" | "inner_tube":
            hole = bore(part.diameter, part.wall_thickness)
            tube = Cylinder(tube_mass(resolve_material(part.material).density, part.length, part.diameter, hole), z, part.length, part.diameter, hole)
            if part.type == "inner_tube":
                return [tube]
            xy = on_skin(part.diameter, _roll(part.angle_deg, side))
            return [replace(tube, z=z + k * (part.spacing or part.length), xy=xy) for k in range(part.count)]
        case "bulkhead":
            if part.inner_diameter >= part.diameter:
                raise ValueError(f"{part.name!r}: the hole has to be smaller than the ring; check 'inner_diameter' and 'diameter'")
            mass = tube_mass(resolve_material(part.material).density, part.thickness, part.diameter, part.inner_diameter)
            return [Cylinder(mass, z + k * part.spacing, part.thickness, part.diameter, part.inner_diameter) for k in range(part.count)]
        case "rail_buttons":
            xy = on_skin(part.height, _roll(part.angle_deg, side))
            return [Cylinder(0.5 * part.mass, z + dz, part.diameter, part.height, xy=xy) for dz in (0.0, part.spacing)]
        case "protuberance":
            width = _disc_diameter(part.frontal_area)
            return [Cylinder(part.mass, z, part.length, width, xy=on_skin(width, math.radians(part.angle_deg)))]
        case "mass":
            return [Cylinder(part.mass, z, part.length, part.diameter, xy=part.offset_xy)]
        case "parachute":
            return [Cylinder(part.mass, z, part.packed_length, part.packed_diameter)]
        case "streamer":
            return [Cylinder(part.mass, z, part.width, 0.0)]
    raise ValueError(f"no model for part type {part.type!r}")


def _roll(angle_deg: float | None, side: float) -> float:
    """Roll angle, rad: the one given, or ``side``."""
    return side if angle_deg is None else math.radians(angle_deg)


def rail_side(stage: Stage) -> float:
    """Roll angle of launch lugs and rail buttons, rad: halfway between the first two fins, clear of all of them."""
    fins = next((p for p in stage.parts if p.type == "fin_set"), None)
    return math.radians(fins.rotation_deg) + math.pi / fins.count if fins else 0.0


def drag_item(part: Part, name: str, body: list[Cylinder]) -> DragItem | None:
    """Drag record of a part on the outside. ``frontal_area`` counts the hole of a launch lug as closed."""
    first = body[0]
    middle = 0.5 * (first.z + body[-1].z + body[-1].length)
    match part.type:
        case "launch_lug":
            area = part.count * _ring_area(part.diameter)
            return DragItem(name, "launch_lug", middle, area, None, part.length, first.xy, first.bore, first.diameter)
        case "rail_buttons":
            return DragItem(name, "rail_button", middle, 2.0 * part.diameter * part.height, None, part.diameter, first.xy, 0.0, part.diameter)
        case "protuberance":
            return DragItem(name, "protuberance", middle, part.frontal_area, part.cd, part.length, first.xy, 0.0, first.diameter)
    return None


def recovery_item(part: Parachute | Streamer, name: str, z_fore: float) -> RecoveryItem:
    """Deployed parachute or streamer, pulling at the forward end of its packed position.

    A streamer has opened once it has travelled its own length through the air.
    """
    if part.type == "parachute":
        if part.spill_hole >= part.diameter:
            raise ValueError(f"{part.name!r}: the spill hole has to be smaller than the canopy")
        area = part.cd * _ring_area(part.diameter, part.spill_hole)
        return RecoveryItem(name, "parachute", area, part.diameter, part.fill_constant, z_fore, part.mass, part.trigger)
    strip = part.length * part.width
    cd = part.cd or streamer_cd(part.length, part.mass / strip)
    diameter = _disc_diameter(strip)
    return RecoveryItem(name, "streamer", cd * strip, diameter, part.length / diameter, z_fore, part.mass, part.trigger)


def streamer_cd(length: float, surface_density: float) -> float:
    """Drag coefficient on the strip area, from length (m) and mass per area (kg/m^2).

    Fit to tests at 6 to 12 m/s in a tunnel 1.2 m long, off by 12 to 27 percent on strips that
    were not part of the fit: S. Niskanen, *OpenRocket technical documentation*, appendix
    "Streamer drag coefficient estimation".
    """
    return 0.034 * (surface_density + 0.025) / 0.105 * (length + 1.0) / length


def _ring_area(diameter: float, hole: float = 0.0) -> float:
    return 0.25 * math.pi * (diameter**2 - hole**2)


def _disc_diameter(area: float) -> float:
    return math.sqrt(4.0 * area / math.pi)
