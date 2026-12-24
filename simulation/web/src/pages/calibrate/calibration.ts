import { api } from "../../api/client";
import type { CalibrationSpec, VehicleSpec } from "../../api/specs";
import type { Note, RunInfo } from "../../api/types";
import { notesFrom } from "../../domain/notes";
import { useQuery, type Query } from "../../state/query";
import { useGrowing } from "../../state/runs";
import type { UnitMeta } from "../../lib/units";

/** What a calibration was started with. */
export type CalibrationConfig = CalibrationSpec & { vehicle: VehicleSpec };

/** Something that was estimated, in SI units: an episode parameter or the error of an instrument. */
export interface Estimate {
  /** "thrust_scale", "gimbal_bias.x", "barometer lag" */
  name: string;
  /** "x" for a factor. */
  unit: string;
  /** What it is worth without this flight, and one standard deviation of what it usually differs by; of a factor, that of its logarithm. */
  usual: number;
  spread: number;
  value: number;
  /** One standard deviation. */
  deviation: number;
  /** 95 percent. */
  interval: [number, number];
  /** Share of the variance beforehand that the record has taken away. */
  learned: number;
}

export interface ParameterEstimate extends Estimate {
  parameter: string;
  component: number;
  /** Says something about that launch only, such as the wind. */
  of_the_day: boolean;
}

/** What has to stand somewhere in the vehicle file for a simulation to need no correction by these parameters. */
export interface VehicleChange {
  /** "stages.0.motors.0.gimbal.travel" */
  path: string;
  /** What stood there for this calibration. Not in results of older versions. */
  before?: unknown;
  value: unknown;
  parameters: string[];
}

export type Misfit = Partial<Record<"fitted" | "held_out", { before: number; after: number }>>;

/** One recorded quantity next to what the simulation says. SI, seconds since liftoff. */
export interface CalibratedChannel {
  name: string;
  label: string;
  unit: string;
  display_unit: string;
  display_scale: number;
  time: number[];
  recorded: number[];
  before: (number | null)[];
  after: (number | null)[];
  /** Holds 90 percent of what is still possible. */
  low: (number | null)[];
  high: (number | null)[];
  /** Of each value in the fit: less than 1 for outliers, 0 for what was not fitted. */
  weight: number[];
  /** Root mean square difference. */
  misfit: Misfit;
}

/** Contents of artifacts/calibration.json; ember_sim.sysid.calibrate describes them. */
export interface Calibration {
  parameters: ParameterEstimate[];
  instruments: Estimate[];
  /** Taken as the vehicle and the weather say, but in doubt by one `spread`. */
  given: Pick<Estimate, "name" | "unit" | "usual" | "spread">[];
  /** Everything that was found and has a place in a vehicle file. Not in results of older versions. */
  vehicle?: VehicleChange[];
  /** Between the parameters, given the record. */
  correlations: number[][];
  inseparable: { names: string[]; text: string }[];
  /** How likely a height as far off as the recorded one is, if all parameters have their usual values. Null without a height; results of older versions lack it. */
  chance?: number | null;
  channels: CalibratedChannel[];
  /** What the parameters cannot explain: `strength` of every kind of error, "force" as a fraction of the force on the rocket. */
  errors: Record<string, { strength: number; time: number }>;
  /**
   * What the instrument shows of the highest point, and how high the calibrated rocket itself is `flown`, which results of older versions lack. Where the
   * window ends before that, also what the log until then foretells: the median `expected`, and `low` to `high` for nine of ten flights. Older results always have these.
   */
  apogee: { recorded: number; before: number; after: number; flown?: number; low?: number; expected?: number; high?: number } | null;
  log: { name: string; liftoff: { time: number; uncertainty: number; method: string }; states: [string, number][] };
  /** Part of the record that was fitted, and until when it can be compared, s since liftoff. */
  window: [number, number];
  horizon: number;
  iterations: number;
  converged: boolean;
  bend: number;
  notes: Note[];
}

export const AVERAGE_THRUST = "average_thrust";

/** Impulse and burn time are what is estimated. Where both were, the average thrust that follows from them comes after them: a static firing shows all three. */
export function estimatesOf({ parameters, correlations }: Pick<Calibration, "parameters" | "correlations">): ParameterEstimate[] {
  const [i, k] = ["thrust_scale", "burn_time_scale"].map((name) => parameters.findIndex((e) => e.name === name)) as [number, number];
  if (i < 0 || k < 0) return parameters;
  const [impulse, time] = [parameters[i]!, parameters[k]!];
  const [a, b] = [impulse.deviation / impulse.value, time.deviation / time.value]; // of the logarithms
  const off = Math.sqrt(a ** 2 + b ** 2 - 2 * correlations[i]![k]! * a * b);
  const [value, spread] = [impulse.value / time.value, Math.hypot(impulse.spread, time.spread)];
  const thrust = {
    ...impulse, name: AVERAGE_THRUST, parameter: AVERAGE_THRUST, spread, value, deviation: value * off, learned: 1 - (off / spread) ** 2,
    interval: [value * Math.exp(-1.96 * off), value * Math.exp(1.96 * off)] as [number, number],
  };
  return parameters.toSpliced(Math.max(i, k) + 1, 0, thrust);
}

/** Recorded quantities in a few words, and in one or two. */
const NAMES: Record<string, readonly [name: string, short: string]> = {
  altitude: ["Altitude", "Altitude"], "position.up": ["Height", "Height"], "position.east": ["Position, east", "East"], "position.north": ["Position, north", "North"], vertical_speed: ["Climb rate", "Climb rate"], speed: ["Speed", "Speed"],
  "specific_force.z": ["Force along the rocket", "Force"], load_factor: ["Specific force", "Force"], "acceleration.up": ["Vertical acceleration", "Acceleration"], tilt: ["Tilt", "Tilt"], "omega.z": ["Roll rate", "Roll rate"],
  "gimbal_command.x": ["Nozzle command, x", "Nozzle x"], "gimbal_command.y": ["Nozzle command, y", "Nozzle y"],
};

export const channelName = ({ name, label }: Pick<CalibratedChannel, "name" | "label">, short = false): string => NAMES[name]?.[short ? 1 : 0] ?? label;

const FORCES = new Set(["specific_force.z", "load_factor", "acceleration.up"]);

/** Whether an accelerometer is among the instruments. */
export const hasForces = (channels: readonly Pick<CalibratedChannel, "name">[]): boolean => channels.some((c) => FORCES.has(c.name));

/** The height says most to people. */
export const inOrder = (channels: readonly CalibratedChannel[]): CalibratedChannel[] => [...channels].sort((a, b) => Number(isHeight(b)) - Number(isHeight(a)));

const isHeight = ({ name }: CalibratedChannel): boolean => name === "altitude" || name === "position.up";

export const channelUnit = ({ unit, display_unit, display_scale }: Pick<CalibratedChannel, "unit" | "display_unit" | "display_scale">): UnitMeta => (display_unit ? { unit, display_unit, display_scale } : { unit });

const FILE = "calibration.json";

const load = async (run: string): Promise<Calibration | null> => {
  const { artifacts } = await api.runs.get(run); // to ask for a file that is not there yet would count as an error
  if (!artifacts.includes(FILE)) return null;
  const result = JSON.parse(await api.runs.artifactText(run, FILE)) as Calibration;
  return { ...result, notes: notesFrom(result.notes) };
};

/** The result of a calibration; null as long as there is none. */
export const useCalibration = (run: RunInfo): Query<Calibration | null> => useGrowing(`calibration:${run.id}`, run, () => load(run.id));

/** That of a finished one, by its id. */
export const useOtherCalibration = (run: string | null): Query<Calibration | null> => useQuery(run && `calibration:${run}`, () => load(run!));

/** What is said about a finished calibration in the list of runs; see _summary in ember_sim/sysid/calibrate.py. */
export interface CalibrationSummary {
  parameters: Record<string, { value: number; deviation: number }>;
}

export const calibrationSummary = (summary: Record<string, unknown>): CalibrationSummary | null => (summary.parameters ? (summary as unknown as CalibrationSummary) : null);
