import type { VehicleSpec } from "../src/api/specs";
import type { Analysis, BodyComponent, MassLine, MeshComponent, Part, Schemas } from "../src/api/types";
import { complete, shapeOf } from "../src/form/schema";
import materials from "./fixtures/materials.json";
import schemas from "./fixtures/schemas.json";

/** Sample vehicles, with rough formulas in place of the simulator's analysis and mesher. */

const shape = shapeOf((schemas as unknown as Schemas).vehicle);
export const completeVehicle = (spec: object): VehicleSpec => complete(shape, spec) as VehicleSpec;

const F15 = { name: "Estes F15", impulse: 49.6, average_thrust: 14.3, burn_time: 3.45, class: "F", diameter: 0.029, length: 0.114, total: 0.102, propellant: 0.06 };

export const VEHICLES: Record<string, VehicleSpec> = {
  atlas: completeVehicle({
    name: "Atlas",
    description: "Thrust-vector-controlled test vehicle, no fins",
    stages: [
      {
        name: "sustainer",
        body: [
          { type: "nose_cone", name: "Nose cone", shape: "ogive", length: 0.25, diameter: 0.09, wall_thickness: 0.0016, material: "pla", finish: "printed_fdm", shoulder_length: 0.05, shoulder_diameter: 0.086 },
          { type: "body_tube", name: "Airframe", length: 0.91, diameter: 0.09, wall_thickness: 0.0015, material: "cardboard" },
        ],
        parts: [
          { type: "mass", name: "Flight computer", kind: "avionics", mass: 0.11, length: 0.09, diameter: 0.07, parent: "Airframe", placement: { anchor: "fore", offset: -0.08 } },
          { type: "mass", name: "Battery", kind: "battery", mass: 0.14, length: 0.08, diameter: 0.04, parent: "Airframe", placement: { anchor: "fore", offset: -0.19 } },
          { type: "parachute", name: "Main parachute", diameter: 0.9, mass: 0.045, packed_length: 0.12, packed_diameter: 0.07, parent: "Airframe", placement: { anchor: "fore", offset: -0.3 }, trigger: { event: "apogee", delay: 0.4 } },
          { type: "bulkhead", name: "TVC bulkhead", thickness: 0.006, diameter: 0.087, parent: "Airframe", placement: { anchor: "aft", offset: 0.14 } },
          { type: "mass", name: "Gimbal mount", kind: "structure", mass: 0.09, length: 0.06, diameter: 0.075, parent: "Airframe", placement: { anchor: "aft", offset: 0.05 } },
        ],
        motors: [{ name: "main", motor: F15.name, station: 0, gimbal: { pivot: 0.09, limit_deg: 5, backlash_deg: 0.2, command_delay: 0.01, moving_mass: 0.03 } }],
      },
    ],
  }),
  pathfinder: completeVehicle({
    name: "Pathfinder 54",
    description: "Finned sport rocket for comparing against OpenRocket",
    stages: [
      {
        name: "sustainer",
        body: [
          { type: "nose_cone", name: "Nose cone", shape: "haack", shape_param: 0, length: 0.23, diameter: 0.0574, material: "polystyrene" },
          { type: "body_tube", name: "Payload bay", length: 0.32, diameter: 0.0574, material: "kraft_phenolic" },
          { type: "body_tube", name: "Booster", length: 0.62, diameter: 0.0574, material: "kraft_phenolic" },
        ],
        parts: [
          { type: "fin_set", name: "Fins", count: 4, root_chord: 0.12, tip_chord: 0.05, span: 0.06, sweep: 0.06, thickness: 0.0032, parent: "Booster", placement: { anchor: "aft", offset: 0.005 } },
          { type: "inner_tube", name: "Motor tube", length: 0.18, diameter: 0.031, parent: "Booster" },
          { type: "parachute", name: "Drogue", diameter: 0.45, mass: 0.03, parent: "Booster", placement: { anchor: "fore", offset: -0.05 } },
          { type: "mass", name: "Altimeter", kind: "avionics", mass: 0.06, length: 0.1, diameter: 0.04, parent: "Payload bay", placement: { anchor: "middle", offset: 0 } },
          { type: "rail_buttons", name: "Rail buttons", parent: "Booster" },
        ],
        motors: [{ name: "main", motor: F15.name, station: -0.005 }],
      },
    ],
  }),
};

interface Placed {
  part: BodyComponent | Part;
  aft: number;
  fore: number;
}

/** Stations of every component of a single-stage vehicle, tail at zero. */
function layout(spec: VehicleSpec): { placed: Placed[]; length: number; diameter: number } {
  const stage = spec.stages[0]!;
  const placed: Placed[] = [];
  const length = stage.body.reduce((sum, c) => sum + (c.length ?? 0), 0);
  let fore = length;
  for (const part of stage.body) {
    placed.push({ part, fore, aft: fore - part.length });
    fore -= part.length;
  }
  for (const part of stage.parts) {
    const parent = placed.find((p) => p.part.name === part.parent) ?? placed[stage.body.length - 1]!;
    const size = partLength(part);
    const { anchor, offset } = part.placement;
    const aft = offset + { aft: parent.aft, fore: parent.fore - size, middle: (parent.aft + parent.fore - size) / 2 }[anchor];
    placed.push({ part, aft, fore: aft + size });
  }
  return { placed, length, diameter: Math.max(...stage.body.map(diameterOf)) };
}

const diameterOf = (c: BodyComponent): number => (c.type === "transition" ? Math.max(c.fore_diameter, c.aft_diameter) : c.diameter);

function partLength(part: Part): number {
  switch (part.type) {
    case "fin_set":
      return part.root_chord;
    case "parachute":
      return part.packed_length;
    case "bulkhead":
      return part.thickness;
    case "rail_buttons":
      return part.spacing;
    case "streamer":
      return 0.05;
    default:
      return part.length;
  }
}

const density = (material: BodyComponent["material"]): number =>
  typeof material === "string" ? (materials.materials.find((m) => m.name === material)?.density ?? 1000) : material.density;

function massOf(part: BodyComponent | Part): number {
  if (part.mass_override !== null && part.mass_override !== undefined) return part.mass_override;
  switch (part.type) {
    case "nose_cone":
      return (Math.PI * part.diameter * part.length * 0.66 + Math.PI * part.shoulder_diameter * part.shoulder_length) * (part.wall_thickness ?? 0.01) * density(part.material);
    case "body_tube":
    case "inner_tube":
      return Math.PI * part.diameter * part.length * part.wall_thickness * density(part.material);
    case "transition":
      return (Math.PI * (part.fore_diameter + part.aft_diameter) * part.length * (part.wall_thickness ?? 0.01) * density(part.material)) / 2;
    case "fin_set":
      return (part.count * part.span * (part.root_chord + part.tip_chord) * part.thickness * density(part.material)) / 2;
    case "bulkhead":
      return ((Math.PI * part.diameter ** 2) / 4) * part.thickness * density(part.material);
    case "launch_lug":
      return 0.002;
    default:
      return part.mass;
  }
}

export function analyze(spec: VehicleSpec): Analysis {
  const { placed, length, diameter } = layout(spec);
  const items: MassLine[] = placed.map(({ part, aft, fore }) => ({ name: part.name, kind: part.type, mass: massOf(part), cg: (aft + fore) / 2 }));
  const motors = spec.stages[0]!.motors.map((mount) => ({
    mount: mount.name, count: mount.positions.length, name: typeof mount.motor === "string" ? mount.motor : (("name" in mount.motor && mount.motor.name) || "Custom motor"),
    impulse: F15.impulse, average_thrust: F15.average_thrust, burn_time: F15.burn_time, class: F15.class,
  }));
  const dryItems = [...items, ...spec.stages[0]!.motors.map((m) => ({ name: `Motor ${m.name}`, kind: "motor", mass: F15.total - F15.propellant, cg: m.station + F15.length / 2 }))];
  const propellant = motors.length * F15.propellant;
  const sum = (list: MassLine[]) => list.reduce((s, i) => s + i.mass, 0);
  const cgOf = (list: MassLine[]) => list.reduce((s, i) => s + i.mass * i.cg, 0) / sum(list);
  const loadedItems = [...dryItems, { name: "Propellant", kind: "propellant", mass: propellant, cg: F15.length / 2 }];
  const inertiaOf = (list: MassLine[]) => {
    const cg = cgOf(list);
    const lateral = list.reduce((s, i) => s + i.mass * ((i.cg - cg) ** 2 + 0.004), 0);
    return [lateral, lateral, (sum(list) * diameter ** 2) / 6];
  };

  // Barrowman, incompressible: nose and fins.
  const nose = placed.find((p) => p.part.type === "nose_cone");
  let slope = nose ? 2 : 0;
  let moment = nose ? 2 * (nose.fore - 0.466 * (nose.fore - nose.aft)) : 0;
  for (const { part, fore } of placed) {
    if (part.type !== "fin_set") continue;
    const midChord = Math.hypot(part.span, part.sweep + part.tip_chord / 2 - part.root_chord / 2);
    const interference = 1 + diameter / 2 / (part.span + diameter / 2);
    const chords = part.root_chord + part.tip_chord;
    const own = (interference * 4 * part.count * (part.span / diameter) ** 2) / (1 + Math.sqrt(1 + ((2 * midChord) / chords) ** 2));
    const back = (part.sweep * (part.root_chord + 2 * part.tip_chord)) / (3 * chords) + (chords - (part.root_chord * part.tip_chord) / chords) / 6;
    slope += own;
    moment += own * (fore - back);
  }
  const cp = slope ? moment / slope : null;
  const cg = { loaded: cgOf(loadedItems), empty: cgOf(dryItems) };
  const margin = (station: number) => (cp === null ? null : (station - cp) / diameter);
  const total = sum(loadedItems);
  return {
    length, diameter, ref_area: (Math.PI * diameter ** 2) / 4,
    mass: { total, dry: total - propellant, propellant },
    cg, cp,
    stability: { loaded: margin(cg.loaded), empty: margin(cg.empty) },
    inertia: { loaded: inertiaOf(loadedItems), empty: inertiaOf(dryItems) },
    thrust_to_weight: motors.length ? (motors.length * F15.average_thrust) / (total * 9.80665) : null,
    motors, items: loadedItems,
    stations: Object.fromEntries(placed.map((p) => [p.part.name, [p.aft, p.fore]])),
    warnings: (margin(cg.loaded) ?? 0) < 1 && !spec.stages[0]!.motors.some((m) => m.gimbal) ? ["The static margin is below one calibre"] : [],
  };
}

// --- mesh ----------------------------------------------------------------------------------------

interface Mesh {
  v: number[];
  f: number[];
}

/** Surface of revolution around z through (z, radius) points. */
function lathe(profile: [number, number][], segments = 48): Mesh {
  const v: number[] = [];
  const f: number[] = [];
  for (const [z, r] of profile) for (let i = 0; i < segments; i++) v.push(r * Math.cos((2 * Math.PI * i) / segments), r * Math.sin((2 * Math.PI * i) / segments), z);
  for (let k = 0; k + 1 < profile.length; k++) {
    for (let i = 0; i < segments; i++) {
      const a = k * segments + i;
      const b = k * segments + ((i + 1) % segments);
      f.push(a, b, b + segments, a, b + segments, a + segments);
    }
  }
  return { v, f };
}

const solid = (aft: number, fore: number, radius: number): Mesh => lathe([[aft, 0], [aft, radius], [fore, radius], [fore, 0]], 32);
const pipe = (aft: number, fore: number, radius: number, wall: number): Mesh =>
  lathe([[aft, radius - wall], [aft, radius], [fore, radius], [fore, radius - wall], [aft, radius - wall]]);

function merge(meshes: Mesh[]): Mesh {
  const out: Mesh = { v: [], f: [] };
  for (const { v, f } of meshes) {
    const base = out.v.length / 3;
    out.v.push(...v);
    out.f.push(...f.map((i) => i + base));
  }
  return out;
}

function plate(outline: [number, number][], thickness: number, angle: number): Mesh {
  const n = outline.length;
  const v = [-1, 1].flatMap((side) =>
    outline.flatMap(([z, r]) => [r * Math.cos(angle) - (side * thickness * Math.sin(angle)) / 2, r * Math.sin(angle) + (side * thickness * Math.cos(angle)) / 2, z]),
  );
  const f: number[] = [];
  for (let i = 1; i + 1 < n; i++) f.push(0, i + 1, i, n, n + i, n + i + 1);
  for (let i = 0; i < n; i++) f.push(i, (i + 1) % n, n + ((i + 1) % n), i, n + ((i + 1) % n), n + i);
  return { v, f };
}

const COLORS: Record<string, string> = {
  nose_cone: "#C9D1DC", body_tube: "#E4E8EE", transition: "#C9D1DC", fin_set: "#7E8CA3", inner_tube: "#A98F6B", bulkhead: "#B99B6B",
  mass: "#5E9C8F", parachute: "#D0587E", streamer: "#D0587E", motor: "#4A505C", rail_buttons: "#5B6270", launch_lug: "#5B6270", protuberance: "#8B94A7",
};

export function meshOf(spec: VehicleSpec): { components: MeshComponent[]; meshes: Mesh[] } {
  const { placed, diameter } = layout(spec);
  const components: MeshComponent[] = [];
  const meshes: Mesh[] = [];
  const add = (name: string, type: string, internal: boolean, mesh: Mesh, color: string | null = null) => {
    components.push({ name, type, internal, color: color ?? COLORS[type] ?? "#8B94A7", opacity: 1 });
    meshes.push(mesh);
  };
  for (const { part, aft, fore } of placed) {
    switch (part.type) {
      case "nose_cone": {
        const [length, r] = [part.length, part.diameter / 2];
        const rho = (r * r + length * length) / (2 * r);
        const profile = Array.from({ length: 29 }, (_, i): [number, number] => {
          const x = length * (1 - Math.cos((Math.PI / 2) * (i / 28)));
          return [fore - x, Math.max(0, Math.sqrt(rho * rho - (length - x) ** 2) + r - rho)];
        });
        const shoulder: [number, number][] = part.shoulder_length > 0 ? [[aft, part.shoulder_diameter / 2], [aft - part.shoulder_length, part.shoulder_diameter / 2], [aft - part.shoulder_length, 0]] : [[aft, 0]];
        add(part.name, part.type, false, lathe([...profile, ...shoulder].reverse()), part.color);
        break;
      }
      case "body_tube":
        add(part.name, part.type, false, pipe(aft, fore, part.diameter / 2, part.wall_thickness), part.color);
        break;
      case "transition":
        add(part.name, part.type, false, lathe([[aft, 0], [aft, part.aft_diameter / 2], [fore, part.fore_diameter / 2], [fore, 0]]), part.color);
        break;
      case "fin_set": {
        const r = diameter / 2;
        const outline: [number, number][] = [[fore, r], [fore - part.sweep, r + part.span], [fore - part.sweep - part.tip_chord, r + part.span], [aft, r]];
        const fins = Array.from({ length: part.count }, (_, i) => plate(outline, part.thickness, (part.rotation_deg * Math.PI) / 180 + (2 * Math.PI * i) / part.count));
        add(part.name, part.type, false, merge(fins), part.color);
        break;
      }
      case "inner_tube":
        add(part.name, part.type, true, pipe(aft, fore, part.diameter / 2, part.wall_thickness), part.color);
        break;
      case "rail_buttons": {
        const button = (z: number) => {
          const mesh = lathe([[0, 0], [0, part.diameter / 2], [part.height, part.diameter / 2], [part.height, 0]], 16);
          return { f: mesh.f, v: mesh.v.map((_, i, all) => [diameter / 2 + all[i - (i % 3) + 2]!, all[i - (i % 3) + 1]!, z + all[i - (i % 3)]!][i % 3]!) };
        };
        add(part.name, part.type, false, merge([button(aft), button(fore)]), part.color);
        break;
      }
      default: {
        const wide = "packed_diameter" in part ? part.packed_diameter : "diameter" in part ? part.diameter : 0.02;
        add(part.name, part.type, part.type !== "launch_lug" && part.type !== "protuberance", solid(aft, fore, (wide || 0.02) / 2), part.color);
      }
    }
  }
  for (const mount of spec.stages[0]!.motors) {
    const { station: z } = mount;
    const r = F15.diameter / 2;
    add(mount.name, "motor", true, lathe([[z - 0.012, 0], [z - 0.012, r * 0.55], [z, r * 0.35], [z, r], [z + F15.length, r], [z + F15.length, 0]], 32));
  }
  return { components, meshes };
}

export const MOTOR = F15;
