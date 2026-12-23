import type { Parachute, Streamer, VehicleSpec } from "../../../api/specs";
import type { Analysis, FlightEvent } from "../../../api/types";
import { motorsOf, type MotorPlacement } from "../../../scene";
import { componentNames } from "../../../state/components";
import type { VehicleMesh } from "../../../state/vehicle";

/** What flies during a part of the flight: the whole vehicle, or what is left after a stage has dropped off. */
export interface Stack {
  mesh: VehicleMesh;
  motors: MotorPlacement[];
  /** s */
  from: number;
  to: number;
}

/**
 * The vehicle after each separation. What stays together has body axes of its own, from its new
 * tail up, and the recorded positions and stations are in those.
 */
export function stacksOf(mesh: VehicleMesh, vehicle: VehicleSpec, stations: Analysis["stations"], events: readonly FlightEvent[]): Stack[] {
  const drops = events.filter((e) => e.name === "separation").map((e) => e.time);
  const names = componentNames(vehicle);
  const motors = motorsOf(vehicle, stations);
  return [0, ...drops].map((from, dropped) => {
    const to = drops[dropped] ?? Infinity;
    if (dropped === 0) return { mesh, motors, from, to };
    const lowest = vehicle.stages.length - 1 - dropped;
    const tail = Math.min(...(vehicle.stages[lowest]?.body ?? []).map((c) => stations[names[lowest]![c.name]!]?.[0] ?? 0));
    const shift = Number.isFinite(tail) ? tail : 0;
    return {
      mesh: { components: mesh.components.filter((c) => middleOf(c.vertices) > shift).map((c) => ({ ...c, vertices: lowered(c.vertices, shift) })) },
      motors: motors.filter((m) => m.stage <= lowest).map((m) => ({ ...m, pivot: m.pivot === null ? null : m.pivot - shift })),
      from, to,
    };
  });
}

function middleOf(vertices: Float32Array): number {
  let [low, high] = [Infinity, -Infinity];
  for (let i = 2; i < vertices.length; i += 3) [low, high] = [Math.min(low, vertices[i]!), Math.max(high, vertices[i]!)];
  return (low + high) / 2;
}

const lowered = (vertices: Float32Array, by: number): Float32Array => vertices.map((v, i) => (i % 3 === 2 ? v - by : v));

/** An open parachute or streamer, as far as it can be seen. */
export interface Canopy {
  id: string;
  kind: "parachute" | "streamer";
  /** When it comes out and when it is full, s. */
  opens: number;
  full: number;
  /** Station of its attachment, m from the tail of what is left of the vehicle. */
  station: number;
  /** Of the inflated canopy, or the width of a streamer, m. */
  width: number;
  /** From the attachment to the canopy, or the length of a streamer, m. */
  length: number;
}

const G = 9.80665;
/** Cloth keeps its length: a flat canopy becomes a cap of this share of its diameter. */
const INFLATED = 2 / Math.PI;

/** The recovery devices that came out during a flight. */
export function canopiesOf(vehicle: VehicleSpec, stations: Analysis["stations"], events: readonly FlightEvent[], stacks: readonly Stack[]): Canopy[] {
  const names = componentNames(vehicle);
  const parts = vehicle.stages.flatMap((stage, i) => stage.parts.filter((p): p is Parachute | Streamer => p.type === "parachute" || p.type === "streamer").map((part) => ({ part, name: names[i]![part.name]! })));
  return events.flatMap((event): Canopy[] => {
    const found = event.name === "deploy" && parts.find(({ name }) => name === event.detail);
    if (!found) return [];
    const { part, name } = found;
    // The analysis knows stations from the tail of the complete vehicle.
    const whole = stacks[0]!.mesh.components.find((c) => c.name === name);
    const now = stacks.findLast((s) => s.from <= event.time)!.mesh.components.find((c) => c.name === name);
    const shift = whole && now ? middleOf(whole.vertices) - middleOf(now.vertices) : 0;
    const common = { id: `${name} ${event.time}`, opens: event.time, station: (stations[name]?.[1] ?? 0) - shift };
    if (part.type === "streamer") return [{ ...common, kind: "streamer", full: event.time + 0.3, width: part.width, length: part.length }];
    // The time it takes to fall through some canopy diameters; see ember_sim.dynamics.recovery.
    const distance = part.fill_constant * part.diameter;
    const filling = (2 * distance) / (event.speed + Math.sqrt(event.speed ** 2 + 2 * G * distance));
    return [{ ...common, kind: "parachute", full: event.time + filling, width: INFLATED * part.diameter, length: part.line_length + part.diameter / 2 }];
  });
}
