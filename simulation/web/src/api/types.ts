/**
 * What the server sends and accepts, as laid down in docs/studio-api.md. Everything is SI.
 * Documents (vehicles, missions, training runs, ...) are typed in specs.ts, which is
 * generated from the Python models.
 */

import type { AeroRunSpec, Atmosphere, Documents, EnvironmentSpec, EstimatorSpec, MissionSpec, MotorMount, Stage, TrainingSpec, VehicleSpec } from "./specs";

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
  /** What else the file told: a CadReport for CAD files, else whatever its reader noted. */
  report: Record<string, unknown>;
}

/** One conclusion of the CAD importer, in a sentence a person can check. */
export interface CadFinding {
  topic: string;
  text: string;
  /** 0 to 1. */
  confidence: number;
}

export interface CadPart {
  name: string;
  /** The assemblies around it, innermost first. */
  inside: string[];
  mass: number;
  cg: [number, number, number];
  /** Empty when its mass was given. */
  material: string;
  /** m^3; 0 for an open surface. */
  volume: number;
  /** Touches the airstream. */
  external: boolean;
  color: string | null;
}

/** How the CAD model of a stage was understood. */
export interface CadReport {
  findings: CadFinding[];
  parts: CadPart[];
  warnings: string[];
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
  /** Fingerprint of the outer shape. An aerodynamic database fits as long as it carries the same one. */
  geometry: string;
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
  /** Null without a gimbal. */
  steering: Steering | null;
  /** The database the vehicle names, and why the flight model leaves it out if it does. */
  aero_database: { file: string; problem: string | null } | null;
  warnings: string[];
}

/** What a gimbal has to overcome, over airspeed; ember_sim/studio/steering.py has the theory. */
export interface Steering {
  /** Name of the motor mount. */
  mount: string;
  /** Of the gimbal, from the tail of the complete vehicle. */
  pivot: number;
  /** m/s, ascending; the moments below have one entry each. */
  speed: number[];
  /** N m per degree of angle of attack, positive when the air turns the rocket over. */
  aero: number[];
  /** N m per degree of deflection. */
  gimbal: number[];
  /** Airspeed at the end of the burn; null for a motor that is not lit on the pad. */
  top_speed: number | null;
  /** Where both moments are equal; null when that is far beyond the top speed. */
  balance_speed: number | null;
  /** Smallest proportional gain, degree per degree, that holds the rocket up to the top speed. */
  min_gain: number | null;
  /** Largest angle of attack it can come back from at the top speed. */
  max_incidence_deg: number | null;
  /** 1/s: how fast the tilt grows without control. */
  growth_rate: number | null;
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
  /** Of one motor, loaded. */
  diameter: number;
  length: number;
  mass: number;
}

export interface MassLine {
  name: string;
  kind: string;
  mass: number;
  cg: number;
  /** Mass by size and material, for a component that was weighed. */
  computed: number | null;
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
  /** Standard atmosphere at the altitude asked for. */
  air: { density: number; pressure: number; temperature: number; sound_speed: number; viscosity: number };
  warnings: string[];
}

/** Coefficients at one condition from a flow solver or a wind tunnel; null for what the source does not know. Angles in rad. */
export interface AeroSample {
  mach: number;
  alpha: number;
  /** Roll angle of the plane the air comes from. */
  phi: number;
  ca: number | null;
  cn: number | null;
  cm: number | null;
  cy: number | null;
  cl: number | null;
  /** Normal force over angle of attack, 1/rad; null at zero incidence. */
  cn_alpha: number | null;
  /** Centre of pressure, m from the tail; null at zero incidence. */
  cp: number | null;
  reynolds: number | null;
  altitude: number;
  power_on: boolean;
  source: string;
  /**
   * Whether the source knows friction and separation. The flight model adds them to samples that lack
   * them, so its curves do not pass through these, and it does not take their axial force.
   */
  viscous: boolean;
}

/** Flow solution `n` of a run, without its fields. */
export interface AeroSolution extends AeroSample {
  n: number;
  converged: boolean | null;
  warnings: string[];
}

export interface AeroRun {
  id: string;
  /** Name of the vehicle it was computed for. */
  vehicle?: string;
  /** Fingerprint of its shape, as in Analysis; null when it is not known. */
  geometry: string | null;
  ref_diameter: number | null;
  solver?: AeroRunSpec["solver"];
  machs?: number[];
  alphas_deg?: number[];
  phis_deg?: number[];
  altitude?: number;
  power_on?: boolean;
  solutions: AeroSolution[];
  /** What the flight model would use: the database, or the converged solutions while there is none. */
  samples: AeroSample[];
  /** Whether it has a database a vehicle can use. */
  database: boolean;
  error?: string;
}

/**
 * Header of a flow solution (ember_sim.aero.solution). Arrays: `mesh_v`, `mesh_f` and `cp` (one per
 * face) for the skin, `s<i>_<field>` for slice i, `h_<name>` for the convergence history.
 */
export interface FlowHeader {
  source: string;
  mach: number;
  alpha: number;
  phi: number;
  ca: number | null;
  cn: number | null;
  cm: number | null;
  reynolds: number | null;
  /** Axial force coefficient by cause. */
  ca_parts: Record<string, number>;
  /** Grid size, time, whether it converged, warnings. */
  info: Record<string, unknown>;
  /** The point in column i and row j lies at `origin + i du + j dv`. */
  slices: { name: string; origin: [number, number, number]; du: [number, number, number]; dv: [number, number, number]; fields: string[] }[];
  history: string[];
}

/** A database in configs/aero. One made from a run has the id of the run. */
export interface AeroDatabaseFile {
  id: string;
  /** What `aero.database` of a vehicle has to say to use it. */
  file: string;
  modified: string;
  geometry?: string;
  ref_diameter?: number;
  description?: string;
  samples?: AeroSample[];
  /** Why the file cannot be used. */
  error?: string;
}

// --- missions ------------------------------------------------------------------------

/** A mission file of the workspace. */
export interface MissionSummary {
  id: string;
  name: string;
  /** The comment the file starts with. */
  description: string;
  modified: string;
  /** Id of the vehicle it was made for; null when the file defines its own. */
  vehicle: string | null;
  flights: number | null;
  /** Why the file cannot be used. */
  error?: string;
}

export interface MissionDocument {
  id: string;
  spec: MissionSpec;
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
  /** Chamber pressure, Pa. */
  pressure: number[];
  /** Burning area over throat area. */
  kn: number[];
  /** How far every burning surface has receded, m. */
  burned_depth: number[];
  /** One per entry of `grains`. */
  sections: GrainSection[];
  specific_impulse: number;
  /** Narrowest port over throat area at ignition; null without a port. */
  port_to_throat: number | null;
  expansion_ratio: number;
  /** Propellant over chamber volume at ignition. */
  volume_loading: number;
}

/** Cross-section of a grain: how far each point of a square around it is from the port, m. Null for an end burner. */
export interface GrainSection {
  diameter: number;
  depth: number[][] | null;
}

/** An imported atmosphere, and what was assumed to fill gaps in its data. */
export interface ImportedWeather {
  atmosphere: Atmosphere;
  notes: string[];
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

/** How a flight ended (ember_sim.sim.statistics.outcome). */
export type Outcome = "landed" | "ballistic" | "lost_control" | "no_liftoff" | "timeout" | "ended" | "failed";

/** One flight of a batch: headline numbers by name, null for what did not happen, and the episode parameters that differ from nominal. */
export type FlightRow = Record<string, unknown> & { outcome: Outcome; parameters: Record<string, number | number[]> };

/** Distribution of one headline number over a batch. */
export interface Spread {
  /** Of the first flight; null when it has no such number. */
  nominal: number | null;
  mean: number;
  std: number;
  min: number;
  p5: number;
  p25: number;
  p50: number;
  p75: number;
  p95: number;
  max: number;
  /** Flights that have the number. */
  count: number;
}

/** Where a batch came down, m east and north of the pad. */
export interface LandingPattern {
  mean: [number, number];
  covariance: number[][];
  /** For 1, 2 and 3 sigma. The azimuth is the compass direction of the long axis. */
  ellipses: { sigma: number; semi_major: number; semi_minor: number; azimuth_deg: number; probability: number }[];
  /** Distance from the mean within which 50, 90, 95 and 99 percent came down. */
  radii: Record<"p50" | "p90" | "p95" | "p99", number>;
}

/** An episode parameter that goes together with a headline number, or with "success". */
export interface Influence {
  parameter: string;
  /** Index of a component, "magnitude" for the length of its deviation, null for a scalar. */
  component: number | "magnitude" | null;
  /** Spearman's rank correlation, -1 to 1. */
  correlation: number;
}

/** ember_sim.sim.statistics.batch_statistics */
export interface BatchStatistics {
  count: number;
  outcomes: Partial<Record<Outcome, number>>;
  success_rate: number;
  /** 95 % confidence interval of the success rate. */
  success_interval: [number, number];
  numbers: Record<string, Spread>;
  altitude: Record<"time" | "nominal" | "p5" | "p25" | "p50" | "p75" | "p95", (number | null)[]>;
  /** Strongest first. A number without an entry depends on nothing that could be told from chance. */
  influences: Record<string, Influence[]>;
  /** Missing with fewer than three landings. */
  landing?: LandingPattern;
}

/** Contents of flights.json. `statistics` is empty until the first flights have come down. */
export interface FlightBatch {
  flights: FlightRow[];
  statistics: BatchStatistics | Record<string, never>;
  /** Numbers of the flights that have a time history. */
  saved: number[];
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
