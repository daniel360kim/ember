import type { VehicleSpec } from "../src/api/specs";
import type { AeroDatabaseFile, AeroResult, AeroRun, AeroSeries, AeroSolution, MetricsRow, RunInfo } from "../src/api/types";
import { encodeEmb1 } from "./emb1";
import type { MockRun } from "./runs";
import { analyze, barrowman, completeVehicle, meshOf, radiusAt, VEHICLES } from "./vehicles";

/** Aerodynamics from formulas: slender bodies, a flat plate for friction, and the potential flow past a half-infinite body. */

const RAD = Math.PI / 180;
const SOUND = 340.3;
/** Iterations of a solver at each condition. */
const ITERATIONS = 24;
/** What each solver finds, over the built-in model: axial and normal force. */
const FINDS: Record<string, [number, number]> = { panel: [NaN, 0.93], lbm: [0.94, 1.06], euler: [0.6, 1.02], "su2-rans": [1.03, 1.03] };

type Coefficients = Record<AeroSeries, number | null>;

function coefficients(spec: VehicleSpec, mach: number, alpha: number, altitude: number, powerOn: boolean): Coefficients {
  const { length, diameter } = analyze(spec);
  const { slope, cp } = barrowman(spec);
  const reynolds = (1.225 * Math.exp(-altitude / 8500) * mach * SOUND * length) / 1.8e-5;
  const along = Math.cos(alpha) * Math.abs(Math.cos(alpha));
  const parts = {
    ca_friction: along * (0.455 / Math.log10(Math.max(reynolds, 1e4)) ** 2.58) * ((4 * length) / diameter),
    ca_pressure: along * (0.01 + 0.25 / (1 + Math.exp((1 - mach) / 0.05))),
    ca_base: along * (0.12 + 0.13 * Math.min(mach, 1) ** 2) * (powerOn ? 0.9 : 1),
  };
  const attached = (slope * Math.sin(2 * alpha)) / 2;
  const separated = ((1.1 * 4 * length) / (Math.PI * diameter)) * Math.sin(alpha) ** 2;
  const cn = attached + separated;
  const station = cn > 1e-9 ? (attached * (cp ?? 0) + (separated * length) / 2) / cn : cp;
  return { ...parts, ca: parts.ca_friction + parts.ca_pressure + parts.ca_base, cn, cm: (cn * (station ?? 0)) / diameter, cp: station, cn_alpha: alpha > 0.004 ? cn / alpha : slope };
}

export function sweep(spec: VehicleSpec, machs: number[], alphasDeg: number[], altitude: number, powerOn: boolean): AeroResult {
  const grid = machs.map((mach) => alphasDeg.map((alpha) => coefficients(spec, mach, alpha * RAD, altitude, powerOn)));
  const names = Object.keys(coefficients(spec, 0.1, 0, 0, false)) as AeroSeries[];
  return {
    mach: machs, alpha_deg: alphasDeg, series: Object.fromEntries(names.map((name) => [name, grid.map((row) => row.map((c) => c[name]))])) as AeroResult["series"],
    air: { density: 1.225 * Math.exp(-altitude / 8500), pressure: 101325 * Math.exp(-altitude / 8000), temperature: 288.15 - 0.0065 * altitude, sound_speed: SOUND, viscosity: 1.8e-5 }, warnings: [],
  };
}

// --- runs ----------------------------------------------------------------------------------------

interface Settings {
  solver: AeroRun["solver"];
  machs: number[];
  alphas_deg: number[];
  altitude: number;
  power_on: boolean;
}

const settingsOf = (run: MockRun): Settings => ({ solver: "panel", machs: [0.1], alphas_deg: [0, 4], altitude: 0, power_on: false, ...run.config });
const conditionsOf = ({ machs, alphas_deg }: Settings) => machs.flatMap((mach) => alphas_deg.map((alphaDeg) => ({ mach, alphaDeg })));
const vehicleOf = ({ config }: MockRun): VehicleSpec => (typeof config.vehicle === "string" ? (VEHICLES[config.vehicle] ?? VEHICLES.atlas!) : completeVehicle(config.vehicle as object));

function sourceOf(solver: AeroRun["solver"], mach: number): string {
  if (solver === "auto") return mach < 0.4 ? "lbm" : "euler";
  return solver === "su2_3d" || solver === "su2_axisymmetric" ? "su2-rans" : solver!;
}

function solve(run: MockRun, n: number): AeroSolution {
  const settings = settingsOf(run);
  const { mach, alphaDeg } = conditionsOf(settings)[n]!;
  const spec = vehicleOf(run);
  const source = sourceOf(settings.solver, mach);
  const [axial, normal] = FINDS[source]!;
  const { ca, cn, cm, cp, cn_alpha } = coefficients(spec, mach, alphaDeg * RAD, settings.altitude, settings.power_on);
  return {
    n, mach, alpha: alphaDeg * RAD, phi: 0, ca: Number.isNaN(axial) ? null : axial * ca!, cn: normal * cn!, cm: normal * cm!, cy: 0, cl: 0,
    cn_alpha: alphaDeg ? normal * cn_alpha! : null, cp: alphaDeg ? cp : null, reynolds: 1.6e5 * 10 * mach, altitude: settings.altitude, power_on: settings.power_on,
    source, viscous: source !== "panel" && source !== "euler", converged: true, warnings: source === "lbm" ? ["fewer than 24 cells across the body: qualitative"] : [],
  };
}

export function describe(run: MockRun): AeroRun {
  const { solver, machs, alphas_deg, altitude, power_on } = settingsOf(run);
  const spec = vehicleOf(run);
  const { geometry, diameter } = analyze(spec);
  const count = run.info.status === "done" ? machs.length * alphas_deg.length : Math.floor(run.metrics.length / ITERATIONS);
  const solutions = Array.from({ length: count }, (_, n) => solve(run, n));
  const database = run.info.status !== "running" && count > 0;
  return { id: run.info.id, vehicle: spec.name, geometry, ref_diameter: diameter, solver, machs, alphas_deg, phis_deg: [0], altitude, power_on, solutions, samples: solutions, database };
}

/** The next iteration of a solver at work. */
export function iterate(run: MockRun): { row: MetricsRow; total: number; text: string; summary: RunInfo["summary"] } {
  const conditions = conditionsOf(settingsOf(run));
  const n = Math.floor(run.metrics.length / ITERATIONS);
  const i = run.metrics.length % ITERATIONS;
  const { ca, cn, cm } = solve(run, n);
  const settled = (value: number | null) => (value ?? 0) * (1 - Math.exp(-i / 4));
  const { mach, alphaDeg } = conditions[n]!;
  return {
    row: { iteration: i * 50, residual: 10 ** (-1 - i / 6), ca: settled(ca), cn: settled(cn), cm: settled(cm) },
    total: conditions.length * ITERATIONS, text: `Mach ${mach}, ${alphaDeg} deg`, summary: { conditions: conditions.length },
  };
}

// --- databases -------------------------------------------------------------------------------------

export const databases = new Map<string, AeroDatabaseFile>();

export function keep(run: MockRun): AeroDatabaseFile {
  const { id, geometry, ref_diameter, samples } = describe(run);
  const file: AeroDatabaseFile = { id, file: `../aero/${id}.json`, modified: new Date().toISOString(), geometry: geometry!, ref_diameter: ref_diameter!, description: run.info.name, samples };
  databases.set(id, file);
  return file;
}

// --- the flow ----------------------------------------------------------------------------------------

type Vec = [number, number, number];

export function flow(run: MockRun, n: number): Uint8Array {
  const spec = vehicleOf(run);
  const { length, diameter } = analyze(spec);
  const { n: _, cn_alpha: _slope, cp: _cp, converged, warnings, source, ...numbers } = solve(run, n);
  const radius = diameter / 2;
  const [sine, cosine] = [Math.sin(numbers.alpha), Math.cos(numbers.alpha)];

  /** Speed of the air over that far away; NaN inside the body and in its wake. */
  const air = ([x, y, z]: Vec): Vec => {
    const r2 = x * x + y * y + 1e-12;
    const body = radiusAt(spec, z);
    if (r2 < body * body || (z < 0 && r2 < radius * radius)) return [NaN, NaN, NaN];
    const ahead = z - (length - radius / 2);
    const source = (cosine * radius ** 2) / 4 / (r2 + ahead * ahead) ** 1.5;
    const q = (body * body) / r2;
    return [source * x - sine * (1 - (q * (x * x - y * y)) / r2), source * y + (sine * 2 * q * x * y) / r2, source * ahead - cosine];
  };
  const pressure = (v: Vec) => (1 - v[0] ** 2 - v[1] ** 2 - v[2] ** 2) / Math.sqrt(Math.max(0.2, Math.abs(1 - numbers.mach ** 2)));

  const arrays: Parameters<typeof encodeEmb1>[1] = {};
  const { components, meshes } = meshOf(spec);
  const skin = { v: [] as number[], f: [] as number[] };
  components.forEach(({ internal }, i) => {
    if (internal) return;
    skin.f.push(...meshes[i]!.f.map((k) => k + skin.v.length / 3));
    skin.v.push(...meshes[i]!.v);
  });
  const corner = (k: number, axis: number) => skin.v[3 * skin.f[k]! + axis]!;
  const cp = Float32Array.from({ length: skin.f.length / 3 }, (__, face) => {
    const [x, y, z] = [0, 1, 2].map((axis) => (corner(3 * face, axis) + corner(3 * face + 1, axis) + corner(3 * face + 2, axis)) / 3) as Vec;
    const out = (1.02 * Math.max(radiusAt(spec, z), Math.hypot(x, y)) + 1e-5) / (Math.hypot(x, y) + 1e-9);
    return pressure(air([x * out, y * out, Math.max(z, 0)]));
  });
  Object.assign(arrays, { mesh_v: [Float32Array.from(skin.v), [skin.v.length / 3, 3]], mesh_f: [Int32Array.from(skin.f), [skin.f.length / 3, 3]], cp });

  const slice = (name: string, origin: Vec, du: Vec, dv: Vec, columns: number, rows: number) => {
    const index = slices.length;
    const points = Array.from({ length: rows * columns }, (__, k) => [0, 1, 2].map((a) => origin[a]! + (k % columns) * du[a]! + Math.floor(k / columns) * dv[a]!) as Vec);
    const velocity = points.map(air);
    arrays[`s${index}_velocity`] = [Float32Array.from(velocity.flat()), [rows, columns, 3]];
    arrays[`s${index}_cp`] = [Float32Array.from(velocity, pressure), [rows, columns]];
    arrays[`s${index}_mach`] = [Float32Array.from(velocity, (v) => numbers.mach * Math.hypot(...v)), [rows, columns]];
    slices.push({ name, origin, du, dv, fields: ["velocity", "cp", "mach"] });
  };
  const slices: object[] = [];
  const [side, step] = [4 * radius, radius / 8];
  slice("symmetry plane", [-side, 0, -5 * radius], [0, 0, step], [step, 0, 0], Math.ceil((length + 9 * radius) / step), 65);
  if (source !== "panel") for (let k = 1; k <= 7; k++) slice(`section ${k}`, [-side, -side, (k * length) / 8], [step, 0, 0], [0, step, 0], 65, 65);

  const history = source === "panel" ? {} : { iteration: 50, residual: 1, ca: numbers.ca!, cn: numbers.cn!, cm: numbers.cm! };
  for (const [name, end] of Object.entries(history)) {
    arrays[`h_${name}`] = Float32Array.from({ length: ITERATIONS }, (__, i) => (name === "iteration" ? i * end : name === "residual" ? 10 ** (-1 - i / 6) : end * (1 - Math.exp(-i / 4))));
  }
  const parts = { pressure: 0.1 * (numbers.ca ?? 0), friction: 0.5 * (numbers.ca ?? 0), base: 0.4 * (numbers.ca ?? 0) };
  const info = { converged, warnings, seconds: source === "panel" ? 1.4 : 96, cells: source === "panel" ? undefined : 1_310_720 };
  return encodeEmb1({ source, ...numbers, ca_parts: numbers.ca === null ? {} : parts, info, slices, history: Object.keys(history) }, arrays);
}
