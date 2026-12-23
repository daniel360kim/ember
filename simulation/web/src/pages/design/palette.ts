import type { Gimbal, MotorMount, Stage, VehicleSpec } from "../../api/specs";
import type { BodyComponent, JsonSchema, Part } from "../../api/types";
import { modelShape, newValue } from "../../form";
import { clean } from "../../lib/units";
import {
  AvionicsIcon, BatteryIcon, CouplerIcon, FinIcon, GimbalIcon, LugIcon, MassIcon, MotorIcon, NoseConeIcon, ParachuteIcon, RingIcon, StageIcon, StreamerIcon, TransitionIcon, TubeIcon, type Icon,
} from "../../ui";
import { addBody, addMotor, addPart, addStage, hostOf, setGimbal, type Edit } from "./edits";
import { KINDS } from "./kinds";
import { componentAt, mountNear, placeOf, serverName } from "./places";
import { axialLength, boreOf, endDiameters, placeInside, spanInside } from "./sizes";

/** What can be added to a vehicle, sized to fit where it goes. */

export interface PaletteItem {
  id: string;
  label: string;
  icon: Icon;
  group: "Body" | "Outside" | "Structure" | "Recovery" | "Electronics and mass" | "Propulsion";
  /** Extra words to find it by. */
  keywords?: string;
  add: (site: Site) => Edit;
  /** Why it cannot be added now. */
  blocked?: (site: Site) => string | null;
}

/** Where a new component goes and what is known about the surroundings. */
export interface Site {
  spec: VehicleSpec;
  schema: JsonSchema;
  stage: number;
  /** The body component that is selected or carries what is selected, if any. */
  body: number | null;
  /** Path of the motor mount that is meant, if there is any. */
  mount: string | null;
  /** The motor in it. */
  motor: { diameter: number; length: number } | null;
  /** Of the complete rocket, kg. */
  mass: number;
}

/** What the analysis tells about the rocket as it is. */
export interface Surroundings {
  motors: readonly { mount: string; diameter: number; length: number }[];
  mass: number;
}

export function siteAt(spec: VehicleSpec, schema: JsonSchema, path: string, { motors, mass }: Surroundings): Site {
  const { kind, stage: at, index } = placeOf(path);
  const stage = kind === "vehicle" ? spec.stages.length - 1 : at;
  const host = kind === "body" ? index : kind === "part" ? hostOf(spec.stages[stage]!, spec.stages[stage]!.parts[index]!) : null;
  const mount = mountNear(spec, path);
  const motor = motors.find((m) => mount !== null && m.mount === serverName(spec, mount)) ?? motors[0] ?? null;
  return { spec, schema, stage, body: host !== null && host >= 0 ? host : null, mount, motor, mass };
}

/** Rounded to a multiple of `step` millimetres. */
const mm = (metres: number, step = 1): number => clean((Math.round((metres * 1000) / step) * step) / 1000);

const DEFAULT_BODY = { diameter: 0.054, length: 0.4 };

/** The schema's defaults with some fields filled in. */
function make<T>({ schema }: Site, model: string, fields: Partial<T>): T {
  return { ...(newValue(modelShape(schema, model)) as T), ...fields };
}

const stageOf = (site: Site): Stage => site.spec.stages[site.stage]!;

/** Diameter of the stage at its thickest tube, for things that are not attached to one. */
const widthOf = (stage: Stage): number => Math.max(DEFAULT_BODY.diameter * Number(stage.body.length === 0), ...stage.body.map((c) => Math.max(...Object.values(endDiameters(c)))));

// --- parts -------------------------------------------------------------------------------------

interface Host {
  index: number;
  length: number;
  /** Outer diameter and the room inside. */
  diameter: number;
  bore: number;
}

/** The body component a part goes to: the selected one if it suits, else a tube that does. */
function hostFor(site: Site, tail: boolean, tubeOnly: boolean): Host | null {
  const { body } = stageOf(site);
  if (body.length === 0) return null;
  const tubes = body.map((c, i) => ({ c, i })).filter(({ c }) => c.type === "body_tube");
  const chosen = site.body !== null && (!tubeOnly || body[site.body]!.type === "body_tube") ? site.body : null;
  const best = tail ? tubes.at(-1) : [...tubes].sort((a, b) => b.c.length - a.c.length)[0];
  const index = chosen ?? best?.i ?? body.length - 1;
  const c = body[index]!;
  return { index, length: c.length, diameter: Math.max(...Object.values(endDiameters(c))), bore: boreOf(c) };
}

interface PartRules<P> {
  type: Part["type"];
  /** End of the parent it is put at. */
  from?: "fore" | "aft" | "middle";
  /** It belongs on or in a tube, not in a nose cone. */
  tubeOnly?: boolean;
  size: (host: Host, site: Site) => Partial<P>;
}

/** Inside things avoid each other; what is outside only avoids other things outside. */
const OUTSIDE = new Set<Part["type"]>(["fin_set", "launch_lug", "rail_buttons", "protuberance"]);

function part<P extends Part>({ type, from = "fore", tubeOnly = false, size }: PartRules<P>, name: string) {
  return (site: Site): Edit => {
    const stage = stageOf(site);
    const host = hostFor(site, from !== "fore", tubeOnly);
    // A CAD model says little about its inside; assume a tube of the usual slenderness.
    const room = host ?? { index: -1, length: DEFAULT_BODY.length, diameter: widthOf(stage), bore: 0.95 * widthOf(stage) };
    const made = make<P>(site, KINDS[type].model, { name, parent: host ? stage.body[host.index]!.name : null, ...size(room, site) } as Partial<P>);
    const neighbours = stage.parts.filter((p) => hostOf(stage, p) === room.index && OUTSIDE.has(p.type) === OUTSIDE.has(type)).map((p) => spanInside(p, room.length));
    const placement = from === "middle" ? { anchor: "middle" as const, offset: 0 } : placeInside(axialLength(made), room.length, neighbours, from);
    return addPart(site.spec, site.stage, { ...made, placement: "placement" in size(room, site) ? made.placement : placement });
  };
}

type Of<T extends Part["type"]> = Extract<Part, { type: T }>;

/** Rods come in three sizes; a lug has to slide on one. */
function lugFor(diameter: number): Partial<Of<"launch_lug">> {
  const rod = diameter < 0.035 ? 0.0032 : diameter < 0.055 ? 0.0048 : 0.00635;
  const outer = mm(rod + 0.0016, 0.1);
  return { diameter: outer, wall_thickness: 0.0004, length: mm(Math.max(0.03, 8 * outer), 5) };
}

/** Canopy for about 5 m/s at touchdown, packed at a typical density. */
function chuteFor(mass: number, bore: number): Partial<Of<"parachute">> {
  const diameter = Math.max(0.3, mm(Math.sqrt((8 * mass * 9.81) / (Math.PI * 1.225 * 0.8 * 25)), 50));
  const canopy = mm(0.065 * (Math.PI / 4) * diameter ** 2, 1);
  const packed = mm(0.8 * bore);
  return { diameter, mass: canopy, line_length: diameter, packed_diameter: packed, packed_length: mm(Math.max(0.03, canopy / 200 / ((Math.PI / 4) * packed ** 2)), 5) };
}

const lump = (kind: Of<"mass">["kind"], mass: number, length: number, diameter: number) => (host: Host): Partial<Of<"mass">> => ({
  kind, mass, length: Math.min(length, mm(host.length / 2)), diameter: Math.min(diameter, mm(0.9 * host.bore)),
});

const motorOf = (site: Site) => site.motor ?? { diameter: 0.029, length: 0.114 };

// --- body, motors, stages ------------------------------------------------------------------------

/** A body component goes behind the selected one, else to the tail. */
const behind = (site: Site): number => (site.body ?? stageOf(site).body.length - 1) + 1;

const noCad = (site: Site): string | null => (stageOf(site).cad ? "The body of this stage is a CAD model" : null);

function addNose(site: Site): Edit {
  const [below] = site.spec.stages[0]!.body;
  const diameter = below ? endDiameters(below).fore : DEFAULT_BODY.diameter;
  const shoulder = below?.type === "body_tube" ? { shoulder_length: mm(0.6 * diameter, 5), shoulder_diameter: mm(boreOf(below) - 0.0002, 0.1) } : {};
  return addBody(site.spec, 0, 0, make<BodyComponent>(site, "NoseCone", { name: "nose cone", length: mm(2.5 * diameter, 5), diameter, material: "pla", finish: "printed_fdm", ...shoulder }));
}

function addTube(site: Site): Edit {
  const { body } = stageOf(site);
  const like = [body[site.body ?? -1], ...body].find((c) => c?.type === "body_tube");
  const above = body[behind(site) - 1];
  const diameter = above ? endDiameters(above).aft : DEFAULT_BODY.diameter;
  return addBody(site.spec, site.stage, behind(site), make<BodyComponent>(site, "BodyTube", {
    name: "body tube", length: mm(4 * diameter, 10), diameter, ...(like?.type === "body_tube" && { wall_thickness: like.wall_thickness, material: like.material, finish: like.finish }),
  }));
}

function addTransition(site: Site): Edit {
  const { body } = stageOf(site);
  const index = behind(site);
  const fore = body[index - 1] ? endDiameters(body[index - 1]!).aft : DEFAULT_BODY.diameter;
  const next = body[index] && endDiameters(body[index]!).fore;
  return addBody(site.spec, site.stage, index, make<BodyComponent>(site, "Transition", {
    name: next || index < body.length ? "transition" : "boat tail", length: mm(fore, 5), fore_diameter: fore, aft_diameter: next && next !== fore ? next : mm(0.8 * fore), material: "pla", finish: "printed_fdm",
  }));
}

/** A motor the stage already uses, else one that fits. */
function addMount(site: Site): Edit {
  const stage = stageOf(site);
  const bore = stage.body.length ? boreOf(stage.body.at(-1)!) : widthOf(stage);
  const motor = stage.motors[0]?.motor ?? (bore >= 0.029 ? "Estes F15" : "AeroTech E18");
  return addMotor(site.spec, site.stage, make<MotorMount>(site, "MotorMount", { name: stage.motors.length ? "motor" : "main", motor, positions: [[0, 0]] }));
}

function addGimbal(site: Site): Edit {
  const at = site.mount!;
  const mount = componentAt(site.spec, at) as MotorMount;
  return setGimbal(site.spec, at, make<Gimbal>(site, "Gimbal", { pivot: mm(mount.station + 0.6 * motorOf(site).length, 5) }));
}

function gimbalBlocked(site: Site): string | null {
  if (site.mount === null) return "Add a motor mount first";
  const steered = site.spec.stages.flatMap((s) => s.motors).find((m) => m.gimbal);
  return steered ? `Only one mount can have a gimbal, and ${steered.name} has it` : null;
}

function addBooster(site: Site): Edit {
  const above = site.spec.stages.at(-1)!;
  const diameter = above.body.length ? endDiameters(above.body.at(-1)!).aft : widthOf(above);
  const mount = above.motors[0]?.motor ?? "Estes F15";
  return addStage(site.spec, make<Stage>(site, "Stage", {
    name: "booster",
    body: [make<BodyComponent>(site, "BodyTube", { name: "booster tube", length: mm(5 * diameter, 10), diameter })],
    motors: [make<MotorMount>(site, "MotorMount", { name: "booster motor", motor: mount, positions: [[0, 0]] })],
  }));
}

export const PALETTE: PaletteItem[] = [
  { id: "nose_cone", label: "Nose cone", icon: NoseConeIcon, group: "Body", add: addNose, blocked: (site) => (site.spec.stages[0]!.cad ? "The body of this stage is a CAD model" : site.spec.stages[0]!.body[0]?.type === "nose_cone" ? "The vehicle has a nose cone" : null) },
  { id: "body_tube", label: "Body tube", icon: TubeIcon, group: "Body", keywords: "airframe section", add: addTube, blocked: noCad },
  { id: "transition", label: "Transition or boat tail", icon: TransitionIcon, group: "Body", keywords: "flare shoulder reducer", add: addTransition, blocked: noCad },
  { id: "stage", label: "Booster stage", icon: StageIcon, group: "Body", keywords: "second stage below", add: addBooster },

  {
    id: "fin_set", label: "Fins", icon: FinIcon, group: "Outside",
    add: part<Of<"fin_set">>({ type: "fin_set", from: "aft", tubeOnly: true, size: ({ diameter: d, length }) => {
      const root = Math.min(mm(1.5 * d), mm(length));
      return { count: 4, root_chord: root, tip_chord: mm(root / 2), span: mm(0.9 * d), sweep: mm(root / 2), thickness: mm(Math.max(0.0015, d / 25), 0.5) };
    } }, "fins"),
  },
  { id: "launch_lug", label: "Launch lug", icon: LugIcon, group: "Outside", keywords: "rod guide", add: part<Of<"launch_lug">>({ type: "launch_lug", from: "middle", tubeOnly: true, size: ({ diameter }) => lugFor(diameter) }, "launch lug") },
  { id: "rail_buttons", label: "Rail buttons", icon: LugIcon, group: "Outside", keywords: "rail guide", add: part<Of<"rail_buttons">>({ type: "rail_buttons", from: "aft", tubeOnly: true, size: ({ length }) => ({ spacing: mm(0.4 * length, 10) }) }, "rail buttons") },
  { id: "protuberance", label: "Camera or fairing", icon: MassIcon, group: "Outside", keywords: "protuberance shroud bump drag", add: part<Of<"protuberance">>({ type: "protuberance", from: "middle", size: ({ diameter: d }) => ({ frontal_area: Number(((0.25 * d) ** 2).toPrecision(2)), length: mm(0.5 * d), mass: 0.01 }) }, "camera") },

  { id: "motor_tube", label: "Motor tube", icon: CouplerIcon, group: "Structure", keywords: "inner tube mount", add: part<Of<"inner_tube">>({ type: "inner_tube", from: "aft", tubeOnly: true, size: (_, site) => ({ length: mm(motorOf(site).length + 0.006, 5), diameter: mm(motorOf(site).diameter + 0.0022, 0.1), wall_thickness: 0.0008, placement: { anchor: "aft", offset: 0 } }) }, "motor tube") },
  { id: "coupler", label: "Coupler", icon: CouplerIcon, group: "Structure", keywords: "inner tube join", add: part<Of<"inner_tube">>({ type: "inner_tube", tubeOnly: true, size: ({ bore, diameter }) => ({ length: mm(2 * diameter, 5), diameter: mm(bore - 0.0002, 0.1), wall_thickness: 0.0015, placement: { anchor: "fore", offset: mm(diameter, 5) } }) }, "coupler") },
  { id: "bulkhead", label: "Bulkhead", icon: RingIcon, group: "Structure", keywords: "plate disc", add: part<Of<"bulkhead">>({ type: "bulkhead", size: ({ bore }) => ({ diameter: mm(bore, 0.1), thickness: bore > 0.09 ? 0.006 : 0.003 }) }, "bulkhead") },
  {
    id: "centering_rings", label: "Centering rings", icon: RingIcon, group: "Structure", keywords: "motor mount rings",
    add: part<Of<"bulkhead">>({ type: "bulkhead", from: "aft", tubeOnly: true, size: ({ bore }, site) => ({
      diameter: mm(bore, 0.1), inner_diameter: Math.min(mm(motorOf(site).diameter + 0.0022, 0.1), mm(0.9 * bore, 0.1)), thickness: 0.003, count: 2, spacing: mm(0.7 * motorOf(site).length, 5), placement: { anchor: "aft", offset: 0.01 },
    }) }, "centering rings"),
  },

  { id: "parachute", label: "Parachute", icon: ParachuteIcon, group: "Recovery", keywords: "chute", add: part<Of<"parachute">>({ type: "parachute", tubeOnly: true, size: ({ bore }, { mass }) => chuteFor(mass, bore) }, "parachute") },
  { id: "streamer", label: "Streamer", icon: StreamerIcon, group: "Recovery", add: part<Of<"streamer">>({ type: "streamer", tubeOnly: true, size: ({ bore }) => { const width = Math.min(0.1, mm(0.9 * bore, 5)); return { width, length: mm(10 * width, 10), mass: mm(10 * width * width * 0.08, 0.1) }; } }, "streamer") },

  { id: "flight_computer", label: "Flight computer", icon: AvionicsIcon, group: "Electronics and mass", keywords: "avionics electronics altimeter board", add: part<Of<"mass">>({ type: "mass", size: lump("avionics", 0.05, 0.1, 0.05) }, "flight computer") },
  { id: "battery", label: "Battery", icon: BatteryIcon, group: "Electronics and mass", keywords: "lipo power", add: part<Of<"mass">>({ type: "mass", size: lump("battery", 0.06, 0.06, 0.035) }, "battery") },
  { id: "servos", label: "Servos", icon: GimbalIcon, group: "Electronics and mass", keywords: "gimbal actuator tvc", add: part<Of<"mass">>({ type: "mass", from: "aft", size: lump("avionics", 0.02, 0.03, 0.06) }, "servos") },
  { id: "payload", label: "Payload", icon: MassIcon, group: "Electronics and mass", add: part<Of<"mass">>({ type: "mass", size: lump("payload", 0.1, 0.08, 0.06) }, "payload") },
  { id: "ballast", label: "Ballast", icon: MassIcon, group: "Electronics and mass", keywords: "nose weight trim", add: part<Of<"mass">>({ type: "mass", size: lump("ballast", 0.02, 0.01, 0.03) }, "ballast") },
  { id: "mass", label: "Other mass", icon: MassIcon, group: "Electronics and mass", keywords: "wiring adhesive hardware", add: part<Of<"mass">>({ type: "mass", size: lump("other", 0.02, 0.05, 0.03) }, "mass") },

  { id: "motor", label: "Motor mount", icon: MotorIcon, group: "Propulsion", keywords: "engine", add: addMount },
  { id: "gimbal", label: "Gimbal", icon: GimbalIcon, group: "Propulsion", keywords: "thrust vectoring tvc steering", add: addGimbal, blocked: gimbalBlocked },
];
