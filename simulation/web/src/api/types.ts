/**
 * What the server sends and accepts, as laid down in docs/studio-api.md. Everything is SI.
 * Documents (vehicles, missions, training runs, ...) are typed in specs.ts, which is
 * generated from the Python models.
 */

import type { Documents, EnvironmentSpec, EstimatorSpec, MissionSpec, MotorMount, Stage, TrainingSpec, VehicleSpec } from "./specs";

// Unions that have no name of their own in the schemas.
export type BodyComponent = Stage["body"][number];
export type Part = Stage["parts"][number];
export type MotorRef = MotorMount["motor"];
export type ControllerSpec = MissionSpec["controller"];
export type TaskSpec = TrainingSpec["task"];
export type AlgorithmSpec = TrainingSpec["algorithm"];

/** One validation failure. `path` is dotted and matches the submitted document. */
export interface FieldError {
  path: string;
  message: string;
}

// --- meta ------------------------------------------------------------------------

export type Tool = "cad" | "gmsh" | "su2" | "compiler" | "onnx" | "gymnasium";

export interface Meta {
  version: string;
  torch: string;
  devices: string[];
  /** Folder with configs/. */
  workspace: string;
  /** Folder with the run directories. */
  runs: string;
  tools: Record<Tool, boolean>;
}

/** JSON Schema as pydantic writes it, plus the annotations of ember_sim.spec.base.F. */
export interface JsonSchema {
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  title?: string;
  description?: string;
  type?: "object" | "array" | "string" | "number" | "integer" | "boolean" | "null";
  const?: unknown;
  enum?: unknown[];
  default?: unknown;
  anyOf?: JsonSchema[];
  oneOf?: JsonSchema[];
  discriminator?: { propertyName: string; mapping: Record<string, string> };
  properties?: Record<string, JsonSchema>;
  required?: string[];
  additionalProperties?: boolean | JsonSchema;
  items?: JsonSchema;
  prefixItems?: JsonSchema[];
  minItems?: number;
  maxItems?: number;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  unit?: string;
  display_unit?: string;
  display_scale?: number;
  group?: string;
  advanced?: boolean;
}

export type SchemaName = keyof Documents;
export type Schemas = Record<SchemaName, JsonSchema>;

/** One recorded time history (ember_sim.sim.result.CHANNELS). */
export interface ChannelInfo {
  label: string;
  unit: string;
  group: string;
  components: string[];
  display_unit: string;
  display_scale: number;
}

/** One quantity that may differ between two flights of the same design. */
export interface ParameterInfo {
  name: string;
  size: number;
  nominal: number;
  unit: string;
  group: string;
  doc: string;
  spread: [number, number] | null;
}

export interface Materials {
  materials: { name: string; density: number; youngs_modulus: number }[];
  finishes: { name: string; roughness: number }[];
}

// --- vehicles --------------------------------------------------------------------

export interface VehicleSummary {
  id: string;
  name: string;
  description: string;
  modified: string;
  length: number | null;
  diameter: number | null;
  mass: number | null;
  /** Why the file cannot be used. */
  error?: string;
}

export interface VehicleDocument {
  id: string;
  spec: VehicleSpec;
}

export interface VehicleImport {
  spec: VehicleSpec;
  warnings: string[];
  report: unknown;
}

export interface LoadedEmpty<T = number> {
  loaded: T;
  empty: T;
}

/** Everything derived from a vehicle without flying it. Stations are from the tail. */
export interface Analysis {
  length: number;
  diameter: number;
  ref_area: number;
  mass: { total: number; dry: number; propellant: number };
  cg: LoadedEmpty;
  cp: number | null;
  /** Static margin in calibres. */
  stability: LoadedEmpty<number | null>;
  inertia: LoadedEmpty<number[]>;
  thrust_to_weight: number | null;
  motors: AnalysisMotor[];
  items: MassLine[];
  /** Component name to its [aft, fore] stations. */
  stations: Record<string, [number, number]>;
  warnings: string[];
}

export interface AnalysisMotor {
  mount: string;
  /** Motors in the mount. */
  count: number;
  name: string;
  impulse: number;
  average_thrust: number;
  burn_time: number;
  class: string;
}

export interface MassLine {
  name: string;
  kind: string;
  mass: number;
  cg: number;
}

export interface MeshComponent {
  name: string;
  type: string;
  internal: boolean;
  color: string;
  opacity: number;
}

export type AeroSeries = "ca" | "cn" | "cm" | "cp" | "cn_alpha" | "ca_friction" | "ca_pressure" | "ca_base";

export interface AeroRequest {
  spec: VehicleSpec;
  machs: number[];
  alphas_deg: number[];
  altitude: number;
  power_on: boolean;
  database?: string | null;
}

/** Coefficients on a grid; every series is indexed [mach][alpha]. */
export interface AeroResult {
  mach: number[];
  alpha_deg: number[];
  series: Record<AeroSeries, (number | null)[][]>;
  warnings: string[];
}

// --- motors and weather ------------------------------------------------------------

export interface MotorSummary {
  id: string;
  name: string;
  manufacturer: string;
  class: string;
  diameter: number;
  length: number;
  impulse: number;
  average_thrust: number;
  burn_time: number;
  total_mass: number;
  propellant_mass: number;
}

export interface MotorCurve extends MotorSummary {
  time: number[];
  thrust: number[];
  mass: number[];
}

export interface GrainMotorResult extends MotorCurve {
  pressure: number[];
  kn: number[];
}

/** Air against height above mean sea level. */
export interface AtmosphereProfile {
  altitude: number[];
  temperature: number[];
  pressure: number[];
  density: number[];
  sound_speed: number[];
  wind_east: number[];
  wind_north: number[];
  sigma: number[];
}

// --- runs --------------------------------------------------------------------------

export type RunKind = "flight" | "train" | "aero" | "evaluate" | "tune" | "calibrate" | "optimize";
export type RunStatus = "queued" | "running" | "stopping" | "done" | "stopped" | "failed";

/** Contents of run.json (ember_sim.runs). */
export interface RunInfo {
  id: string;
  kind: RunKind;
  name: string;
  status: RunStatus;
  created: string;
  started?: string;
  ended?: string;
  updated?: string;
  progress: number;
  progress_text?: string;
  summary: Record<string, unknown>;
  error?: string;
  git?: { commit?: string; branch?: string; dirty?: boolean };
  versions?: Record<string, string>;
}

export interface RunDetail {
  info: RunInfo;
  config: Record<string, unknown>;
  checkpoints: string[];
  snapshots: number[];
  artifacts: string[];
}

export type MetricsRow = Record<string, number | string | boolean | null>;

export interface LogRow {
  time: string;
  level: string;
  text: string;
}

/** A slice of an append-only stream; pass `next` as `since` to continue. */
export interface Rows<T> {
  rows: T[];
  next: number;
}

export interface FlightEvent {
  name: string;
  time: number;
  altitude: number;
  speed: number;
  detail: string;
}

/** Contents of flights.json: one summary per flight, and statistics over them. */
export interface FlightBatch {
  flights: Record<string, unknown>[];
  statistics: Record<string, unknown>;
}

export interface FlightHeader {
  events: FlightEvent[];
  summary: Record<string, number | null>;
  parameters: Record<string, unknown>;
  warnings: string[];
  channels: string[];
}

// --- control and deployment -----------------------------------------------------------

export interface ControlRequest {
  vehicle: string | VehicleSpec;
  environment?: EnvironmentSpec;
  controller: ControllerSpec;
  estimator?: EstimatorSpec;
  time?: number;
}

export type DeployTarget = "cpp" | "onnx" | "torchscript";

// --- live updates ------------------------------------------------------------------------

export type LiveEvent =
  | { type: "run"; info: RunInfo }
  | { type: "removed"; id: string }
  | ({ type: "metrics"; id: string } & Rows<MetricsRow>)
  | ({ type: "log"; id: string } & Rows<LogRow>)
  | { type: "snapshot"; id: string; iteration: number };
