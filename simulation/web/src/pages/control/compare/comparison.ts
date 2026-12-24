import { api } from "../../../api/client";
import type { EvaluationSpec, VehicleSpec } from "../../../api/specs";
import type { ControllerSpec, Influence, RunInfo } from "../../../api/types";
import type { Query } from "../../../state/query";
import { useGrowing } from "../../../state/runs";

/** What a comparison was started with. */
export type CompareConfig = EvaluationSpec & { vehicle: VehicleSpec };

/** Contents of artifacts/comparison.json of a comparison or a search; ember_sim.control.evaluate describes them. Angles in deg. */
export interface Comparison {
  /** How many each contender has flown so far. */
  flights: number;
  /** What is compared. Three are about the angle between the nose and where the guidance wants it, see {@link angleOf}. */
  measures: Record<string, Measure>;
  contenders: Contender[];
  pairs: Pair[];
  /** By name of the contender, one entry per flight. */
  results: Record<string, { outcome: FlightOutcome[]; lost_at: (number | null)[] } & Record<string, (number | null)[]>>;
  /** For each flight what was not nominal about it. */
  parameters: Record<string, number | number[]>[];
}

export type FlightOutcome = "held" | "lost" | "no_liftoff" | "failed";

export interface Measure {
  label: string;
  unit: string;
  /** 1 if more is better, -1 if less is. */
  better: 1 | -1;
}

export type Percentile = "p5" | "p25" | "p50" | "p75" | "p95";

export interface Contender {
  name: string;
  controller: ControllerSpec;
  estimator: string;
  /** With the 95 % confidence interval of the rate. */
  held: { count: number; rate: number; interval: [number, number] };
  outcomes: Partial<Record<FlightOutcome, number>>;
  numbers: Record<string, Partial<Record<Percentile | "mean" | "max", number>>>;
  /** Percentiles of that angle over the flights, under its name. */
  tilt?: History;
  error?: History;
  influences: Record<string, Influence[]>;
  /** Which parameter would have saved lost flights if it had been nominal. */
  causes: { examined: number[]; saved_by: { parameter: string; share: number }[] } | null;
}

type History = Partial<Record<Percentile | "time", number[]>>;

/** Two contenders flight by flight. Differences are first minus second, over the flights that both held. */
export interface Pair {
  first: string;
  second: string;
  both: number;
  only_first: number;
  only_second: number;
  neither: number;
  /** How likely so large a difference in flights held would be by chance. */
  p_value: number;
  differences: Record<string, { mean: number; interval: [number, number]; first_better: number }>;
}

/** The angle that a comparison is about: the tilt, or the error against an attitude that the guidance asks for instead of upright. Names of its measures begin like this. */
export type Angle = "tilt" | "error";

/** `named`: anything with measures by their names. */
export const angleOf = (named: Record<string, unknown>): Angle => ("error_rms_deg" in named ? "error" : "tilt");

const FILE = "comparison.json";

/** What a comparison or a search has found so far; null as long as there is nothing. */
export const useComparison = (run: RunInfo): Query<Comparison | null> =>
  useGrowing(`comparison:${run.id}`, run, async () => {
    const { artifacts } = await api.runs.get(run.id); // to ask for a file that is not there yet would count as an error
    return artifacts.includes(FILE) ? (JSON.parse(await api.runs.artifactText(run.id, FILE)) as Comparison) : null;
  });
