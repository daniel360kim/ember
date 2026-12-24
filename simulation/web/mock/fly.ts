import type { EmberArray } from "../src/api/emb1";
import type { EnvironmentSpec, MissionSpec, VehicleSpec } from "../src/api/specs";
import type { AtmosphereProfile, BatchStatistics, FlightBatch, FlightRow, Influence, JsonSchema, MissionSummary, RunInfo, Spread } from "../src/api/types";
import { complete, shapeOf } from "../src/form/schema";
import schemas from "./fixtures/schemas.json";
import { simulateFlight, type MockFlight } from "./flight";
import { analyze, VEHICLES } from "./vehicles";

/** Mission files, the air by height, and batches of flights with their statistics. */

const shape = shapeOf(schemas.mission as unknown as JsonSchema);
export const completeMission = (spec: object): MissionSpec => complete(shape, spec) as MissionSpec;

/** What the server keeps of a run: every default filled in, and the vehicle inline. */
export function flownMission(config: Record<string, unknown>): MissionSpec & { vehicle: VehicleSpec } {
  const vehicle = typeof config.vehicle === "string" ? VEHICLES[config.vehicle] : (config.vehicle as VehicleSpec);
  return { ...completeMission({ ...config, vehicle: "" }), vehicle: vehicle! };
}

const breeze = { site: { name: "home field", elevation: 200 }, wind: { model: "power_law", speed: 2.5, from_deg: 250 }, turbulence: { model: "dryden", intensity: 0.15 } };
const hop = { vehicle: "atlas", environment: breeze, launch: { mode: "rail", rail_length: 1.8 }, controller: { type: "pid", kp: 0.8, ki: 0.1, kd: 0.15 }, estimator: { type: "mahony" } };
const dispersions = { parameters: { thrust_scale: { low: 0.95, high: 1.05 }, wind_offset: { low: [-3, -3, 0], high: [3, 3, 0] } } };

const missions = new Map<string, { spec: MissionSpec; description: string; modified: string }>();

export function keepMission(id: string, spec: object, description = missions.get(id)?.description ?? ""): { id: string; spec: MissionSpec } {
  const kept = completeMission(spec);
  missions.set(id, { spec: kept, description, modified: new Date().toISOString() });
  return { id, spec: kept };
}

keepMission("atlas-hop", { name: "Atlas hop", ...hop }, "One flight as it would go at the field.");
keepMission("atlas-monte-carlo", { name: "Atlas Monte Carlo", ...hop, flights: 200, dispersions }, "How often does it come home, and where does it land?");
keepMission("pathfinder-drift", { name: "Pathfinder drift", vehicle: "pathfinder", environment: breeze, launch: { mode: "rail", rail_length: 1.8, elevation_deg: 85, azimuth_deg: 250 }, flights: 100, dispersions });

export const listMissions = (): MissionSummary[] =>
  [...missions].map(([id, { spec, description, modified }]) => ({ id, name: spec.name, description, modified, vehicle: typeof spec.vehicle === "string" ? spec.vehicle : null, flights: spec.flights }));
export const findMission = (id: string): { id: string; spec: MissionSpec } | null => (missions.has(id) ? { id, spec: missions.get(id)!.spec } : null);
export const dropMission = (id: string): boolean => missions.delete(id);

export function profile({ site, wind, turbulence, atmosphere }: EnvironmentSpec): AtmosphereProfile {
  const altitude = [0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 1000, 2000, 4000, 7000, 10_000];
  const levels = atmosphere.profile;
  const speed = altitude.map((h) => (wind.model === "none" ? 0 : wind.model === "constant" ? wind.speed : wind.speed * (Math.min(h, wind.gradient_height) / wind.reference_height) ** wind.exponent));
  const from = (wind.from_deg * Math.PI) / 180;
  const temperature = altitude.map((h) => 288.15 - 0.0065 * (h + site.elevation));
  const pressure = temperature.map((t) => 101_325 * (t / 288.15) ** 5.2559);
  return {
    altitude, temperature, pressure, density: pressure.map((p, i) => p / (287.05 * temperature[i]!)), sound_speed: temperature.map((t) => Math.sqrt(1.4 * 287.05 * t)),
    wind_east: speed.map((v) => (wind.model === "profile" ? (levels[0]?.wind_east ?? 0) : -Math.sin(from) * v)), wind_north: speed.map((v) => (wind.model === "profile" ? (levels[0]?.wind_north ?? 0) : -Math.cos(from) * v)),
    sigma: speed.map((v) => turbulence.intensity * v),
  };
}

/** The nominal flight of a mission. Of all its settings only the wind makes a difference here. */
export function previewOf(mission: Record<string, unknown>): MockFlight {
  const { vehicle, environment } = flownMission(mission);
  const { altitude, wind_east, wind_north } = profile(environment);
  const aloft = altitude.indexOf(50);
  return simulateFlight(analyze(vehicle), 0, false, [wind_east[aloft]!, wind_north[aloft]!]);
}

// --- batches -----------------------------------------------------------------------------------------

const batches = new Map<string, MockFlight[]>();

/** The first `count` flights of a run. */
export function flightsOf(run: string, vehicle: VehicleSpec, count: number): MockFlight[] {
  const flights = batches.get(run) ?? [];
  const analysis = analyze(vehicle);
  while (flights.length < count) flights.push(simulateFlight(analysis, flights.length));
  batches.set(run, flights);
  return flights.slice(0, count);
}

/** Leaning further than this is called losing control, rad. */
const LOST = 0.35;

const rowOf = ({ summary, parameters }: MockFlight): FlightRow => ({ outcome: summary.max_tilt! > LOST ? "lost_control" : "landed", ...summary, parameters });

function spreadOf(values: number[]): Spread {
  const sorted = values.toSorted((a, b) => a - b);
  const at = (p: number) => sorted[Math.round(p * (sorted.length - 1))]!;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const std = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length);
  return { nominal: values[0]!, mean, std, min: at(0), p5: at(0.05), p25: at(0.25), p50: at(0.5), p75: at(0.75), p95: at(0.95), max: at(1), count: values.length };
}

function correlation(a: number[], b: number[]): number {
  const [x, y] = [spreadOf(a), spreadOf(b)];
  return a.reduce((sum, v, i) => sum + (v - x.mean) * (b[i]! - y.mean), 0) / (a.length * x.std * y.std || 1);
}

function landing(east: number[], north: number[]): BatchStatistics["landing"] {
  const [x, y] = [spreadOf(east), spreadOf(north)];
  const across = correlation(east, north) * x.std * y.std;
  const [middle, half] = [(x.std ** 2 + y.std ** 2) / 2, Math.hypot((x.std ** 2 - y.std ** 2) / 2, across)];
  const azimuth_deg = ((Math.PI / 2 - Math.atan2(2 * across, x.std ** 2 - y.std ** 2) / 2) * 180) / Math.PI;
  const [major, minor] = [Math.sqrt(middle + half), Math.sqrt(Math.max(0, middle - half))];
  const away = spreadOf(east.map((e, i) => Math.hypot(e - x.mean, north[i]! - y.mean)));
  return {
    mean: [x.mean, y.mean], covariance: [[x.std ** 2, across], [across, y.std ** 2]], radii: { p50: away.p50, p90: away.p95, p95: away.p95, p99: away.max },
    ellipses: [1, 2, 3].map((sigma) => ({ sigma, semi_major: sigma * major, semi_minor: sigma * minor, azimuth_deg, probability: 1 - Math.exp(-(sigma ** 2) / 2) })),
  };
}

export function batchOf(flights: MockFlight[]): FlightBatch {
  if (flights.length === 0) return { flights: [], statistics: {}, saved: [] };
  const rows = flights.map(rowOf);
  const column = (name: string) => rows.map((r) => r[name] as number);
  const names = Object.keys(flights[0]!.summary);
  const good = rows.filter((r) => r.outcome === "landed").length;
  const share = good / rows.length;
  const varied: [string, Influence["component"], number[]][] = [
    ["thrust_scale", null, flights.map((f) => Number(f.parameters.thrust_scale ?? 1))], ...[0, 1].map((k): [string, number, number[]] => ["wind_offset", k, flights.map((f) => (f.parameters.wind_offset as number[] | undefined)?.[k] ?? 0)]),
  ];
  const influence = (values: number[]) =>
    varied.map(([parameter, component, x]) => ({ parameter, component, correlation: correlation(x, values) })).filter((i) => Math.abs(i.correlation) > 2 / Math.sqrt(rows.length)).sort((a, b) => Math.abs(b.correlation) - Math.abs(a.correlation));
  const time = Array.from({ length: 120 }, (_, i) => (i / 119) * Math.max(...column("flight_time")));
  const altitude = time.map((t) => spreadOf(flights.map((f) => f.data.altitude![0][Math.round(t / 0.02)] ?? 0)));
  const statistics: BatchStatistics = {
    count: rows.length, outcomes: good < rows.length ? { landed: good, lost_control: rows.length - good } : { landed: good },
    success_rate: share, success_interval: [Math.max(0, share - 2 / rows.length - 0.02), Math.min(1, share + 0.01)],
    numbers: Object.fromEntries(names.map((name) => [name, spreadOf(column(name))])),
    altitude: { time, nominal: altitude.map((s) => s.nominal), p5: altitude.map((s) => s.p5), p25: altitude.map((s) => s.p25), p50: altitude.map((s) => s.p50), p75: altitude.map((s) => s.p75), p95: altitude.map((s) => s.p95) },
    influences: Object.fromEntries(["apogee", "max_tilt", "landing_speed", "drift"].map((name) => [name, influence(column(name))] as const).filter(([, found]) => found.length > 0)),
    landing: rows.length > 2 ? landing(column("landing_east"), column("landing_north")) : undefined,
  };
  return { flights: rows, statistics, saved: rows.map((_, n) => n) };
}

/** What a run says about its flights; mirrors run_summary in ember_sim/sim/mission.py. */
export function flightSummary(flights: MockFlight[]): RunInfo["summary"] {
  const { flights: rows, statistics } = batchOf(flights);
  const { parameters: _, ...nominal } = rows[0]!;
  const { count, success_rate, outcomes, numbers } = statistics as BatchStatistics;
  return count === 1 ? nominal : { flights: count, success_rate, outcomes, spread: numbers, nominal };
}

/** Channels of all flights on a common clock, as [flight][time][component], NaN after the end of each. */
export function ensembleOf(flights: MockFlight[], channels: string[], points: number, end?: number): { header: Record<string, unknown>; arrays: Record<string, [EmberArray, number[]]> } {
  const last = end ?? Math.max(...flights.map((f) => f.time.at(-1)!));
  const time = Float64Array.from({ length: points }, (_, i) => (i / (points - 1)) * last);
  const arrays = Object.fromEntries(
    channels.map((name): [string, [EmberArray, number[]]] => {
      const size = flights[0]!.data[name]![1][1] ?? 1;
      const values = flights.flatMap((f) => [...time].flatMap((t) => Array.from({ length: size }, (_, c) => (t > f.time.at(-1)! + 0.02 ? NaN : f.data[name]![0][Math.min(f.time.length - 1, Math.round(t / 0.02)) * size + c]!))));
      return [name, [Float32Array.from(values), size === 1 ? [flights.length, points] : [flights.length, points, size]]];
    }),
  );
  return { header: { flights: flights.map((_, n) => n) }, arrays: { time: [time, [points]], ...arrays } };
}
