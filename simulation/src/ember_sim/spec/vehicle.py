"""Declarative description of a rocket.

A vehicle is a list of stages, uppermost first. Each stage has

  * ``body``   external components stacked nose to tail (nose cones, tubes, transitions),
  * ``parts``  things attached to or inside a body component (fins, chutes, masses, ...),
  * ``motors`` motor mounts, optionally gimbaled,

or, instead of ``body``, a ``cad`` model. Placement along the axis always uses +z toward
the nose, the same direction as the body frame.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, PositiveFloat, ValidationInfo, field_validator, model_validator

from .base import F, Spec
from .materials import Finish, MaterialRef, resolve_material

SCHEMA = "ember.vehicle/2"


class Placement(Spec):
    """Aligns an edge of the part with the same edge of its parent, then shifts it."""

    anchor: Literal["fore", "middle", "aft"] = F("aft", "Edge of the part aligned with the same edge of the parent")
    offset: float = F(0.0, "Shift from the anchor, positive toward the nose", unit="m")


class _Component(Spec):
    name: str = F("", "Unique name; generated from the type when left blank")
    comment: str = F("", "Free text", advanced=True)
    color: Optional[str] = F(None, "Display colour, #RRGGBB", pattern="^#[0-9A-Fa-f]{6}$", advanced=True)
    mass_override: Optional[float] = F(None, "Weighed mass; replaces the computed one and scales inertia with it", unit="kg", ge=0, group="Mass", advanced=True)
    cg_override: Optional[float] = F(None, "Measured CG, from the component's aft end toward the nose", unit="m", group="Mass", advanced=True)


class _Solid(_Component):
    material: MaterialRef = F("cardboard", "Material name or an inline definition", group="Material")

    @field_validator("material")
    @classmethod
    def _known_material(cls, v: MaterialRef) -> MaterialRef:
        resolve_material(v)
        return v


class _Skin(_Solid):
    finish: Finish = F("regular_paint", "Surface finish, sets skin-friction roughness", group="Material")


NoseShape = Literal["conical", "ogive", "elliptical", "power", "parabolic", "haack"]

#: Smallest exponent of the power series. At 0.1 a nose has 63 percent of its full radius after a hundredth of its length. Below
#: that it is a cylinder with a flat face, whose lift at the rim the aerodynamic models get wrong, in the end even its sign.
LEAST_EXPONENT = 0.1


def _no_flat_face(exponent: Optional[float], info: ValidationInfo) -> Optional[float]:
    if exponent is not None and exponent < LEAST_EXPONENT and info.data.get("shape") == "power":
        raise ValueError(f"the exponent of a power series has to be at least {LEAST_EXPONENT:g}, or the shape ends in a flat face")
    return exponent


class NoseCone(_Skin):
    type: Literal["nose_cone"] = "nose_cone"
    shape: NoseShape = F("ogive", "Profile family", group="Geometry")
    shape_param: Optional[float] = F(
        None,
        "Ogive: 1 tangent, <1 secant. Power: exponent, from 0.1. Parabolic: K'. Haack: C (0 von Karman, 0.333 LV-Haack). Blank uses 1, 0.5, 1, 0",
        ge=0, le=1, group="Geometry",
    )
    length: float = F(..., "Exposed length", unit="m", gt=0, group="Geometry")
    diameter: float = F(..., "Base diameter", unit="m", gt=0, group="Geometry")
    tip_radius: float = F(0.0, "Spherical tip blunting radius", unit="m", ge=0, group="Geometry", advanced=True)
    wall_thickness: Optional[float] = F(0.002, "Shell thickness; blank means solid", unit="m", gt=0, group="Geometry")
    shoulder_length: float = F(0.0, "Length of the shoulder inside the tube below", unit="m", ge=0, group="Shoulder")
    shoulder_diameter: float = F(0.0, "Shoulder outer diameter", unit="m", ge=0, group="Shoulder")
    shoulder_wall_thickness: Optional[float] = F(None, "Shoulder wall; blank uses the shell thickness", unit="m", gt=0, group="Shoulder", advanced=True)

    _shape_param = field_validator("shape_param")(_no_flat_face)


class BodyTube(_Skin):
    type: Literal["body_tube"] = "body_tube"
    length: float = F(..., "Length", unit="m", gt=0, group="Geometry")
    diameter: float = F(..., "Outer diameter", unit="m", gt=0, group="Geometry")
    wall_thickness: float = F(0.001, "Wall thickness", unit="m", gt=0, group="Geometry")


class Transition(_Skin):
    """Flare or boat-tail between two diameters."""

    type: Literal["transition"] = "transition"
    shape: NoseShape = F("conical", "Profile family", group="Geometry")
    shape_param: Optional[float] = F(None, "As for nose cones", ge=0, le=1, group="Geometry")
    length: float = F(..., "Length", unit="m", gt=0, group="Geometry")
    fore_diameter: float = F(..., "Diameter at the nose end", unit="m", gt=0, group="Geometry")
    aft_diameter: float = F(..., "Diameter at the tail end", unit="m", gt=0, group="Geometry")
    wall_thickness: Optional[float] = F(0.002, "Shell thickness; blank means solid", unit="m", gt=0, group="Geometry")

    _shape_param = field_validator("shape_param")(_no_flat_face)


BodyComponent = Annotated[Union[NoseCone, BodyTube, Transition], Field(discriminator="type")]


class _Attached(Spec):
    parent: Optional[str] = F(None, "Body component it belongs to; blank means the aft-most one")
    placement: Placement = F(doc="Position along the parent", default_factory=Placement)


class FinControl(Spec):
    """Makes a fin set steerable."""

    limit_deg: float = F(15.0, "Deflection limit", unit="deg", gt=0)
    time_constant: float = F(0.03, "First-order servo lag", unit="s", gt=0)
    rate_limit_deg_s: float = F(400.0, "Slew limit", unit="deg/s", gt=0)
    axes: Literal["roll", "pitch_yaw", "all"] = F("all", "Which body axes the mixer drives")


class FinSet(_Attached, _Skin):
    type: Literal["fin_set"] = "fin_set"
    count: int = F(3, "Number of fins, evenly spaced", ge=1, le=12, group="Geometry")
    shape: Literal["trapezoidal", "elliptical", "freeform"] = F("trapezoidal", "Planform", group="Geometry")
    root_chord: float = F(0.1, "Chord at the body", unit="m", gt=0, group="Geometry")
    tip_chord: float = F(0.05, "Chord at the tip (trapezoidal)", unit="m", ge=0, group="Geometry")
    span: float = F(0.05, "Exposed semi-span, body surface to tip", unit="m", gt=0, group="Geometry")
    sweep: float = F(0.03, "Axial distance the tip leading edge sits behind the root leading edge", unit="m", group="Geometry")
    points: Optional[list[tuple[float, float]]] = F(None, "Freeform outline [aft from root leading edge, outward], m; the first and last point lie on the body", group="Geometry", advanced=True)
    thickness: float = F(0.003, "Fin thickness", unit="m", gt=0, group="Geometry")
    section: Literal["square", "rounded", "airfoil", "double_wedge"] = F("square", "Edge treatment, drives pressure drag", group="Geometry")
    cant_deg: float = F(0.0, "Incidence relative to the body axis; positive spins the rocket about +z", unit="deg", ge=-20, le=20, group="Geometry")
    rotation_deg: float = F(0.0, "Roll position of the first fin from body +x", unit="deg", group="Geometry", advanced=True)
    control: Optional[FinControl] = F(None, "Servo-driven fins", group="Control", advanced=True)
    material: MaterialRef = F("plywood_birch", "Material name or an inline definition", group="Material")

    @model_validator(mode="after")
    def _freeform_has_points(self) -> "FinSet":
        if self.shape == "freeform" and (self.points is None or len(self.points) < 3):
            raise ValueError("a freeform fin needs at least three outline points")
        return self


class LaunchLug(_Attached, _Solid):
    type: Literal["launch_lug"] = "launch_lug"
    diameter: float = F(0.007, "Outer diameter", unit="m", gt=0)
    wall_thickness: float = F(0.0005, "Wall thickness", unit="m", gt=0)
    length: float = F(0.05, "Length of each lug", unit="m", gt=0)
    count: int = F(1, "Number of lugs", ge=1)
    spacing: Optional[float] = F(None, "Distance between the aft ends of neighbouring lugs; blank lays them end to end", unit="m", gt=0, advanced=True)
    angle_deg: Optional[float] = F(None, "Roll position from body +x; blank puts them midway between two fins", unit="deg", advanced=True)


class RailButtons(_Attached, _Component):
    type: Literal["rail_buttons"] = "rail_buttons"
    diameter: float = F(0.0097, "Outer diameter", unit="m", gt=0)
    height: float = F(0.0097, "Height above the body", unit="m", gt=0)
    spacing: float = F(0.3, "Axial distance between the two buttons", unit="m", gt=0)
    mass: float = F(0.003, "Mass of the pair", unit="kg", ge=0)
    angle_deg: Optional[float] = F(None, "Roll position from body +x; blank puts them midway between two fins", unit="deg", advanced=True)


class Protuberance(_Attached, _Component):
    """Anything else in the airstream, described by its own drag area."""

    type: Literal["protuberance"] = "protuberance"
    frontal_area: float = F(..., "Frontal area", unit="m^2", display=("cm^2", 1e4), gt=0)
    cd: float = F(1.0, "Drag coefficient on the frontal area", ge=0)
    length: float = F(0.02, "Axial length", unit="m", gt=0)
    angle_deg: float = F(0.0, "Roll position from body +x (off-axis drag makes a moment)", unit="deg")
    mass: float = F(0.0, "Mass", unit="kg", ge=0)


class InnerTube(_Attached, _Solid):
    """Motor tube, coupler or any concentric internal cylinder."""

    type: Literal["inner_tube"] = "inner_tube"
    length: float = F(..., "Length", unit="m", gt=0)
    diameter: float = F(..., "Outer diameter", unit="m", gt=0)
    wall_thickness: float = F(0.001, "Wall thickness", unit="m", gt=0)


class Bulkhead(_Attached, _Solid):
    """Disc or centering ring."""

    type: Literal["bulkhead"] = "bulkhead"
    thickness: float = F(..., "Axial thickness", unit="m", gt=0)
    diameter: float = F(..., "Outer diameter", unit="m", gt=0)
    inner_diameter: float = F(0.0, "Hole diameter", unit="m", ge=0)
    count: int = F(1, "Number of identical rings", ge=1)
    spacing: float = F(0.0, "Axial distance between rings", unit="m", ge=0)
    material: MaterialRef = F("plywood_birch", "Material name or an inline definition", group="Material")

    @model_validator(mode="after")
    def _hole_fits(self) -> "Bulkhead":
        if self.inner_diameter >= self.diameter:
            raise ValueError("the hole is as large as the ring; check inner_diameter")
        return self


class MassPart(_Attached, _Component):
    """Electronics, battery, payload, ballast: a known mass in a cylindrical envelope."""

    type: Literal["mass"] = "mass"
    kind: Literal["avionics", "battery", "payload", "recovery", "ballast", "structure", "other"] = F("other", "Used for display only")
    mass: float = F(..., "Mass", unit="kg", ge=0)
    length: float = F(0.0, "Envelope length (0 = point mass)", unit="m", ge=0)
    diameter: float = F(0.0, "Envelope diameter", unit="m", ge=0)
    offset_xy: tuple[float, float] = F((0.0, 0.0), "Lateral position of its CG", unit="m", advanced=True)


class RecoveryTrigger(Spec):
    event: Literal["apogee", "altitude", "time", "burnout", "never"] = F(
        "apogee", "What opens it. When the controller is the firmware, its state machine takes the place of the apogee")
    after: Optional[str] = F(None, "Motor mount for 'burnout'; blank means the first of its stage to burn out", advanced=True)
    altitude: float = F(150.0, "Height above ground for 'altitude', on the way down", unit="m", display=("m", 1.0), ge=0)
    time: float = F(0.0, "Seconds after liftoff for 'time'", unit="s", ge=0)
    delay: float = F(0.0, "Delay after the event (ejection charge)", unit="s", ge=0)


class Parachute(_Attached, _Component):
    type: Literal["parachute"] = "parachute"
    diameter: float = F(0.5, "Flat (nominal) canopy diameter", unit="m", gt=0)
    cd: float = F(0.8, "Drag coefficient on the flat canopy area (0.75 to 0.8 flat sheet, 1.5 to 2.2 toroidal)", gt=0)
    spill_hole: float = F(0.0, "Spill hole diameter", unit="m", ge=0, advanced=True)
    fill_constant: float = F(8.0, "Inflation distance in canopy diameters", gt=0, advanced=True)
    line_length: float = F(0.5, "Shroud line plus bridle length", unit="m", ge=0)
    mass: float = F(0.02, "Canopy, lines and protector", unit="kg", ge=0)
    packed_length: float = F(0.08, "Packed length", unit="m", gt=0, advanced=True)
    packed_diameter: float = F(0.03, "Packed diameter", unit="m", gt=0, advanced=True)
    trigger: RecoveryTrigger = F(doc="Deployment event", default_factory=RecoveryTrigger)

    @model_validator(mode="after")
    def _hole_fits(self) -> "Parachute":
        if self.spill_hole >= self.diameter:
            raise ValueError("the spill hole is as large as the canopy")
        return self


class Streamer(_Attached, _Component):
    type: Literal["streamer"] = "streamer"
    length: float = F(1.0, "Length", unit="m", gt=0)
    width: float = F(0.05, "Width", unit="m", gt=0)
    cd: Optional[float] = F(None, "Drag coefficient on strip area; blank estimates it from length and mass per area", gt=0)
    mass: float = F(0.005, "Mass", unit="kg", ge=0)
    trigger: RecoveryTrigger = F(doc="Deployment event", default_factory=RecoveryTrigger)


Part = Annotated[
    Union[FinSet, LaunchLug, RailButtons, Protuberance, InnerTube, Bulkhead, MassPart, Parachute, Streamer],
    Field(discriminator="type"),
]


# --- propulsion ------------------------------------------------------------------


class ThrustCurve(Spec):
    """A motor given as a measured thrust curve."""

    kind: Literal["curve"] = "curve"
    name: str = F("custom", "Designation")
    manufacturer: str = ""
    time: list[float] = F(..., "Sample times from ignition", unit="s")
    thrust: list[float] = F(..., "Thrust at sea-level pressure", unit="N")
    propellant_mass: float = F(..., "Propellant mass", unit="kg", gt=0)
    total_mass: float = F(..., "Loaded motor mass", unit="kg", gt=0)
    diameter: float = F(..., "Case outer diameter", unit="m", gt=0)
    length: float = F(..., "Case length", unit="m", gt=0)
    propellant_diameter: Optional[float] = F(None, "Grain outer diameter; blank uses 0.85 of the case", unit="m", gt=0)
    propellant_length: Optional[float] = F(None, "Grain stack length; blank uses the case length", unit="m", gt=0)
    propellant_offset: Optional[float] = F(None, "Grain centre from the motor's aft end; blank centres it", unit="m", ge=0)
    core_diameter: float = F(0.0, "Initial port diameter", unit="m", ge=0)
    burn: Literal["core", "end"] = F("core", "Core burns outward, end burns forward from the nozzle (Estes black powder)")
    exit_diameter: Optional[float] = F(None, "Nozzle exit diameter; blank estimates it from the thrust", unit="m", gt=0, advanced=True)
    case_cg: Optional[float] = F(None, "CG of the empty motor from its aft end; blank uses mid-length", unit="m", ge=0, advanced=True)
    case_inertia: Optional[tuple[float, float]] = F(None, "Transverse and axial inertia of the empty motor about its CG; blank treats it as a tube", unit="kg m^2", advanced=True)

    @model_validator(mode="after")
    def _consistent(self) -> "ThrustCurve":
        if len(self.time) != len(self.thrust) or len(self.time) < 2:
            raise ValueError("time and thrust need the same length, at least 2")
        if any(b <= a for a, b in zip(self.time, self.time[1:])):
            raise ValueError("thrust-curve times must be strictly increasing")
        if self.propellant_mass > self.total_mass:
            raise ValueError("propellant mass exceeds total mass")
        return self


class Grain(Spec):
    geometry: Literal["bates", "endburner", "star", "finocyl", "moonburner", "c_slot", "rod_tube"] = F("bates", "Port geometry")
    outer_diameter: float = F(..., "Grain outer diameter", unit="m", gt=0)
    length: float = F(..., "Grain length", unit="m", gt=0)
    core_diameter: float = F(0.0, "Core or port diameter", unit="m", ge=0)
    count: int = F(1, "Identical grains in the stack", ge=1)
    inhibited_ends: int = F(0, "Inhibited end faces: 1 is the forward one; ignored by end burners", ge=0, le=2)
    params: dict[str, float] = F(doc="Extra dimensions of star, finocyl, slot and rod grains in SI; names in propulsion.GRAIN_PARAMETERS", default_factory=dict)


class PropellantSpec(Spec):
    name: str = F("APCP", "Propellant name")
    density: float = F(1750.0, "Density", unit="kg/m^3", gt=0)
    burn_rate_coeff: float = F(3.5e-5, "a in r = a P^n (r m/s, P Pa)", gt=0)
    burn_rate_exponent: float = F(0.32, "n in r = a P^n", ge=0, lt=1)
    combustion_temperature: float = F(2800.0, "Chamber temperature", unit="K", gt=0)
    molar_mass: float = F(0.0235, "Exhaust molar mass", unit="kg/mol", gt=0)
    gamma: float = F(1.21, "Exhaust ratio of specific heats", gt=1)


class NozzleSpec(Spec):
    throat_diameter: float = F(..., "Throat diameter", unit="m", gt=0)
    exit_diameter: float = F(..., "Exit diameter", unit="m", gt=0)
    divergence_deg: float = F(15.0, "Exit cone half angle", unit="deg", ge=0, le=45)
    efficiency: float = F(0.95, "Thrust-coefficient efficiency", gt=0, le=1)
    throat_length: float = F(0.0, "Throat length", unit="m", ge=0, advanced=True)


class GrainMotor(Spec):
    """A motor computed from propellant, grains and nozzle by internal ballistics."""

    kind: Literal["grain"] = "grain"
    name: str = F("custom grain motor", "Designation")
    propellant: PropellantSpec = F(doc="Propellant properties", default_factory=PropellantSpec)
    grains: list[Grain] = F(..., "Grain stack, forward first", min_length=1)
    nozzle: NozzleSpec = F(..., "Nozzle geometry")
    case_mass: float = F(..., "Inert mass (case, closures, nozzle)", unit="kg", ge=0)
    case_diameter: float = F(..., "Case outer diameter", unit="m", gt=0)
    case_length: float = F(..., "Case length", unit="m", gt=0)
    case_cg: Optional[float] = F(None, "CG of the empty motor from its aft end; blank uses mid-length", unit="m", ge=0, advanced=True)
    case_inertia: Optional[tuple[float, float]] = F(None, "Transverse and axial inertia of the empty motor about its CG; blank treats it as a tube", unit="kg m^2", advanced=True)
    grain_position: Optional[float] = F(None, "Centre of the grain stack from the motor's aft end; blank centres it in the case", unit="m", ge=0, advanced=True)
    grain_spacing: float = F(0.0, "Gap between neighbouring grains", unit="m", ge=0, advanced=True)


class MotorFile(Spec):
    """A motor read from a RASP .eng, RockSim .rse or .csv file.

    A thrust curve alone does not describe a motor, so a .csv also needs header lines such as
    ``# propellant_mass: 0.060``; propulsion.files lists them.
    """

    kind: Literal["file"] = "file"
    path: str = F(..., "Path relative to the vehicle file or the motor library")
    designation: Optional[str] = F(None, "Which motor, when the file holds several")


MotorRef = Union[str, Annotated[Union[ThrustCurve, GrainMotor, MotorFile], Field(discriminator="kind")]]


class Ignition(Spec):
    event: Literal["launch", "time", "burnout", "apogee", "altitude", "command", "never"] = F(
        "launch", "What lights it. A 'command' comes from the controller; a policy for landing gives it")
    delay: float = F(0.0, "Delay after the event", unit="s", ge=0)
    altitude: float = F(0.0, "Height above ground while descending, for 'altitude'", unit="m", display=("m", 1.0), ge=0)
    after: Optional[str] = F(None, "Mount whose burnout triggers it, for 'burnout'")


class CrossMount(Spec):
    """One servo tilts the motor toward body x, the other toward body y."""

    type: Literal["xy"] = "xy"


class PolarMount(Spec):
    """One servo turns the mount about the axis of the rocket, the other tilts the motor to both sides within the plane that this
    selects. What the gimbal says about its servo is then about the one that tilts."""

    type: Literal["polar"] = "polar"
    range_deg: tuple[float, float] = F((-90.0, 90.0), "Ends of the rotation: directions toward which the motor tilts there, from body x toward body y. Less than 180 between them leaves directions out of reach", unit="deg")
    rate_limit_deg_s: float = F(410.0, "Rotation speed under load, that of an MG90 measured on Ember's mount; the flight computer asks for no more", unit="deg/s", gt=0)
    time_constant: float = F(0.027, "Time constant of the rotation servo, as for the one that tilts", unit="s", gt=0)
    damping_ratio: float = F(0.9, "Second-order damping ratio of the rotation servo", gt=0, advanced=True)
    hold_deg: float = F(0.25, "Deflection below which the mount does not turn, because the direction of so small a command means little", unit="deg", ge=0, advanced=True)
    overrun_deg: float = F(20.0, "How far past a stop the wanted direction may lie before the mount swings round to the other side", unit="deg", ge=0, le=90, advanced=True)
    spin_inertia: float = F(0.0, "Inertia of all that turns, with the motor, about the axis of the rocket, which rolls the other way", unit="kg m^2", ge=0, advanced=True)

    @field_validator("range_deg")
    @classmethod
    def _wide_enough(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 < v[1] - v[0] <= 360.0:
            raise ValueError("the second end of the rotation has to lie above the first, by 360 degrees at most")
        return v


GimbalMount = Annotated[Union[CrossMount, PolarMount], Field(discriminator="type")]


class Gimbal(Spec):
    """Thrust-vector-control mount with its two servos."""

    pivot: float = F(..., "Pivot station from the stage's aft end", unit="m")
    mount: GimbalMount = F(doc="Whether the servos tilt the motor about two crossed axes, or one turns the mount and the other tilts it", default_factory=CrossMount)
    limit_deg: float = F(5.0, "Mechanical deflection limit: of each axis, or of the tilt of a polar mount to both sides", unit="deg", gt=0, le=45)
    model: Literal["second_order", "first_order"] = F("second_order", "Servo model; first_order reproduces v1", group="Servo")
    time_constant: float = F(0.03, "Time constant (first order) or 1/natural frequency (second order)", unit="s", gt=0, group="Servo")
    damping_ratio: float = F(0.9, "Second-order damping ratio", gt=0, group="Servo")
    rate_limit_deg_s: Optional[float] = F(200.0, "Nozzle slew limit; blank means unlimited", unit="deg/s", gt=0, group="Servo")
    accel_limit_deg_s2: Optional[float] = F(None, "Nozzle angular acceleration limit", unit="deg/s^2", gt=0, group="Servo", advanced=True)
    deadband_deg: float = F(0.0, "Command change the servo ignores", unit="deg", ge=0, group="Servo", advanced=True)
    backlash_deg: float = F(0.0, "Peak-to-peak linkage free play", unit="deg", ge=0, group="Servo")
    resolution_deg: float = F(0.0, "Command quantization at the nozzle", unit="deg", ge=0, group="Servo", advanced=True)
    command_delay: float = F(0.0, "PWM frame plus servo transport delay", unit="s", ge=0, group="Servo")
    zero_deg: tuple[float, float] = F((0.0, 0.0), "How far the thrust leans toward body x and y when the nozzle is told to stand in the middle; a calibration finds it", unit="deg", group="Linkage", advanced=True)
    travel: tuple[PositiveFloat, PositiveFloat] = F((1.0, 1.0), "How far the nozzle turns toward body x and y for each degree that it is told to; a calibration finds it", group="Linkage", advanced=True)
    moving_mass: float = F(0.0, "Mount mass that swings with the motor", unit="kg", ge=0, group="Inertia")
    moving_cg: float = F(0.0, "CG of that mass above the pivot (negative is below)", unit="m", group="Inertia")
    moving_inertia: float = F(0.0, "Transverse inertia of that mass about its CG", unit="kg m^2", ge=0, group="Inertia", advanced=True)


class MotorMount(Spec):
    name: str = F("main", "Mount name")
    motor: MotorRef = F(..., "Library name such as 'Estes F15', a file, a thrust curve or a grain design")
    station: float = F(0.0, "Motor aft end from the stage's aft end (negative hangs out the back)", unit="m")
    positions: list[tuple[float, float]] = F([(0.0, 0.0)], "Lateral position of each motor in the cluster", unit="m", min_length=1)
    cant_deg: float = F(0.0, "Outward cant of off-axis motors", unit="deg", advanced=True)
    nozzle_exit_diameter: Optional[float] = F(None, "For altitude compensation and power-on base drag; blank uses the motor's own", unit="m", gt=0, advanced=True)
    ignition: Ignition = F(doc="Ignition event", default_factory=Ignition)
    gimbal: Optional[Gimbal] = F(None, "Thrust vectoring for this mount")


# --- whole-vehicle options ---------------------------------------------------------


class MeasuredMass(Spec):
    """Bench measurements of the airframe without motors. Overrides the component sum."""

    mass: float = F(..., "Airframe mass, motors removed", unit="kg", gt=0)
    cg: tuple[float, float, float] = F(..., "CG (x, y, z from the stage's aft end), motors removed", unit="m")
    inertia: Optional[tuple[float, float, float]] = F(None, "Ixx, Iyy, Izz about that CG; blank scales the computed inertia", unit="kg m^2")
    products: tuple[float, float, float] = F((0.0, 0.0, 0.0), "Products of inertia Ixy, Ixz, Iyz (tensor entries)", unit="kg m^2", advanced=True)


class CadModel(Spec):
    """A CAD file standing in for the ``body`` components."""

    file: str = F(..., "STEP, IGES, BREP, STL, OBJ, 3MF or GLB")
    unit_scale: Optional[float] = F(None, "Metres per file unit; blank reads it from the file or assumes millimetres", gt=0)
    nose_direction: Literal["auto", "+x", "-x", "+y", "-y", "+z", "-z"] = F("auto", "Which file axis points at the nose")
    default_material: MaterialRef = F("pla", "Material for parts without an assignment")
    part_materials: dict[str, MaterialRef] = F(doc="Material by name of a part or of an assembly around it", default_factory=dict)
    part_masses: dict[str, float] = F(doc="Weighed mass by name, kg; for an assembly it covers everything inside", default_factory=dict)
    ignore_parts: list[str] = F(doc="Parts left out of mass and aerodynamics", default_factory=list)
    finish: Finish = F("printed_fdm", "Surface finish")


class Stage(Spec):
    name: str = F("sustainer", "Stage name")
    body: list[BodyComponent] = F(doc="External components, nose to tail", default_factory=list)
    cad: Optional[CadModel] = F(None, "CAD model used instead of 'body'")
    parts: list[Part] = F(doc="Fins, recovery, masses and internals", default_factory=list)
    motors: list[MotorMount] = F(doc="Motor mounts", default_factory=list)
    measured: Optional[MeasuredMass] = F(None, "Bench-measured mass properties")
    separation: Ignition = F(doc="When this stage drops off (ignored on the uppermost stage)", default_factory=lambda: Ignition(event="burnout", delay=0.5))

    @model_validator(mode="after")
    def _fill_names(self) -> "Stage":
        if not self.body and self.cad is None:
            raise ValueError(f"stage {self.name!r} needs either 'body' components or a 'cad' model")
        if self.body and self.cad is not None:
            raise ValueError(f"stage {self.name!r} has both 'body' and 'cad'; use one")
        seen: set[str] = set()
        for c in [*self.body, *self.parts, *self.motors]:
            base = c.name or getattr(c, "type", "motor")
            name, k = base, 2
            while name in seen:
                name, k = f"{base} {k}", k + 1
            seen.add(name)
            if c.name != name:
                object.__setattr__(c, "name", name)
        bodies = {c.name for c in self.body}
        for p in self.parts:
            if p.parent is not None and self.body and p.parent not in bodies:
                raise ValueError(f"{p.name!r} is attached to unknown body component {p.parent!r}")
        return self


class ReactionWheel(Spec):
    max_torque: float = F(0.02, "Peak torque about the roll axis", unit="N m", gt=0)
    max_momentum: float = F(0.01, "Momentum at which it saturates", unit="N m s", gt=0)
    time_constant: float = F(0.02, "Torque response lag", unit="s", gt=0)


class Airbrakes(Spec):
    area: float = F(..., "Total exposed area at full deployment", unit="m^2", display=("cm^2", 1e4), gt=0)
    cd: float = F(1.2, "Drag coefficient on that area", gt=0)
    station: float = F(..., "Station from the stage's aft end", unit="m")
    time_constant: float = F(0.1, "Deployment lag", unit="s", gt=0)


class Imu(Spec):
    """Defaults: ST LSM6DSR as the Ember firmware configures it.

    Output rate and full scales follow from its register writes (CTRL1_XL 0xA4, CTRL2_G 0xAC,
    gyro LPF1 off). Noise densities and the LPF2 corner are datasheet figures quoted
    second-hand; the datasheet itself could not be opened when they were entered.
    """

    rate: float = F(6660.0, "Samples per second delivered to the estimator", unit="Hz", gt=0)
    gyro_noise_density: float = F(8.7e-5, "Gyro white noise", unit="rad/s/rtHz", ge=0)
    gyro_bias_instability: float = F(1.5e-4, "Gyro in-run bias drift, 1 sigma", unit="rad/s", ge=0)
    gyro_range_dps: float = F(2000.0, "Full scale", unit="deg/s", gt=0)
    accel_noise_density: float = F(5.9e-4, "Accelerometer white noise", unit="m/s^2/rtHz", ge=0)
    accel_range_g: float = F(16.0, "Full scale", unit="g", gt=0)
    bits: int = F(16, "Converter resolution", ge=8, le=24)
    bandwidth: float = F(1440.0, "Low-pass bandwidth", unit="Hz", gt=0)


class Barometer(Spec):
    """Defaults: Bosch BMP388 as the Ember firmware configures it (50 Hz, x8, IIR coefficient 3).

    The filter alone delays by three samples; the noise figure is unverified.
    """

    rate: float = F(50.0, "Samples per second", unit="Hz", gt=0)
    noise: float = F(1.2, "RMS pressure noise", unit="Pa", ge=0)
    time_constant: float = F(0.07, "Filter plus vent lag", unit="s", ge=0)


class Avionics(Spec):
    station: Optional[float] = F(None, "IMU station from the stage's aft end; blank uses the CG", unit="m")
    offset_xy: tuple[float, float] = F((0.0, 0.0), "IMU lateral offset", unit="m", advanced=True)
    control_rate: float = F(100.0, "Control loop rate", unit="Hz", gt=0)
    compute_delay: float = F(0.002, "Sensor read to servo write", unit="s", ge=0)
    imu: Imu = F(doc="Inertial sensor", default_factory=Imu)
    barometer: Barometer = F(doc="Pressure sensor", default_factory=Barometer)


class Structure(Spec):
    flexible: bool = F(False, "Add the first lateral bending mode to the dynamics")
    frequency_hz: Optional[float] = F(None, "Measured first bending frequency; blank computes it from the tubes", unit="Hz", gt=0)
    damping_ratio: float = F(0.02, "Structural damping ratio", ge=0, lt=1)


class AeroOptions(Spec):
    database: Optional[str] = F(None, "Aerodynamic database file (panel, CFD or wind tunnel) blended over the built-in model")
    drag_factor: float = F(1.0, "Factor on the computed drag, for a rocket whose flights have shown another one; a calibration finds it", gt=0, advanced=True)
    strips: int = F(24, "Axial strips for distributed body loads", ge=4, le=200, advanced=True)
    cp_override: Optional[float] = F(None, "Force the static centre of pressure to this station (testing only)", unit="m", advanced=True)
    cd_override: Optional[float] = F(None, "Force the zero-lift drag coefficient (testing only)", ge=0, advanced=True)
    laminar_fraction: Optional[float] = F(None, "Fraction of the body length with laminar flow; blank estimates it from speed and finish, 0 is turbulent from the tip", ge=0, le=1, advanced=True)


class VehicleSpec(Spec):
    schema_: str = Field(SCHEMA, alias="schema")
    name: str = F(..., "Vehicle name")
    description: str = F("", "Free text")
    stages: list[Stage] = F(..., "Uppermost stage first", min_length=1)
    avionics: Avionics = F(doc="Flight computer and sensors", default_factory=Avionics)
    structure: Structure = F(doc="Airframe flexibility", default_factory=Structure)
    aero: AeroOptions = F(doc="Aerodynamic model options", default_factory=AeroOptions)
    reaction_wheel: Optional[ReactionWheel] = F(None, "Roll control wheel")
    airbrakes: Optional[Airbrakes] = F(None, "Deployable airbrakes")
    metadata: dict[str, Any] = F(doc="Anything an importer wants to keep", default_factory=dict)

    @field_validator("schema_")
    @classmethod
    def _version(cls, v: str) -> str:
        if v != SCHEMA:
            raise ValueError(f"unsupported vehicle schema {v!r}, expected {SCHEMA!r}")
        return v
