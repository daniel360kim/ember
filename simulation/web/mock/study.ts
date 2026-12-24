import type { OptimizationSpec } from "../src/api/specs";
import type { MetricsRow } from "../src/api/types";
import type { Metric } from "../src/pages/design/study/metrics";
import type { Design, Study } from "../src/pages/design/study/study";
import { getIn, placeName } from "../src/lib/path";
import { random } from "./random";

/** Design studies: less of everything goes higher and is less stable, whatever the dimension is. */

const METRIC: Record<OptimizationSpec["objective"], Metric> = { maximize_apogee: "apogee", target_apogee: "apogee", minimize_mass: "mass", minimize_drift: "drift", maximize_wind: "wind_limit" };

function flown(places: readonly number[]): Design["metrics"] {
  const size = places.reduce((sum, p) => sum + p, 0) / places.length;
  const waste = places.reduce((sum, p, i) => sum + (p - size) ** 2 * (1 + i), 0);
  return {
    apogee: 690 - 160 * size - 60 * waste, drift: 210 - 60 * size, mass: 0.18 + 0.05 * size, length: 0.6, thrust_to_weight: 7.9 - 1.2 * size, min_stability: 0.6 + 2 * size - 0.3 * waste, max_stability: 1.7 + 2 * size,
    rail_exit_speed: 17.8 - 0.6 * size, max_acceleration: 135 - 20 * size, max_mach: 0.47 - 0.06 * size, landing_speed: 4.4 + 0.6 * size,
    wind_limit: 9 + 6 * size - 2 * waste, max_tilt: 0.03 - 0.01 * size, nozzle_use: 0.45 - 0.1 * size,
  };
}

/** What a study knows after some rounds. */
export function studyOf(config: OptimizationSpec, rounds: number): Study {
  const { objective, target, variables, constraints, population, iterations } = config;
  const metric = METRIC[objective];
  const limits = constraints.flatMap(({ metric: name, low, high }) => [...(low === null ? [] : [{ metric: name, low, price: null }]), ...(high === null ? [] : [{ metric: name, high, price: null }])]);
  const draw = random(5);
  const design = (iteration: number, values: number[]): Design => {
    const metrics = flown(values.map((v, i) => (v - variables[i]!.low) / (variables[i]!.high - variables[i]!.low)));
    return { iteration, values, metrics, usable: limits.every((l) => ("low" in l ? metrics[l.metric]! >= l.low! : metrics[l.metric]! <= l.high!)), problem: "" };
  };
  const cost = ({ metrics, usable }: Design): number => (usable ? 0 : 1e6) + (objective.startsWith("maximize") ? -metrics[metric]! : target === null ? metrics[metric]! : Math.abs(metrics[metric]! - target));
  const designs = [design(0, variables.map(({ path }) => Number(getIn(config.vehicle, path.split(".")))))];
  const best = () => designs.reduce((least, d, i) => (cost(d) < cost(designs[least]!) ? i : least), 0);
  for (let round = 1; round <= rounds; round++) {
    const from = designs[best()]!;
    const reach = 0.4 * 0.75 ** round;
    for (let k = 0; k < population; k++) designs.push(design(round, variables.map(({ low, high }, i) => Math.min(high, Math.max(low, from.values[i]! + reach * (high - low) * draw.normal())))));
  }
  const over = rounds >= iterations;
  const dimension = { unit: "m", display_unit: "mm", display_scale: 1000 };
  return {
    objective: { name: objective, metric, target }, designs, best: best(), slopes: {}, finished: over ? "all iterations are done" : "", notes: [],
    variables: variables.map(({ path, low, high }) => ({ path, low, high, label: placeName(config.vehicle, path).replace(": ", " "), ...(path.endsWith("count") ? { unit: "" } : dimension) })),
    limits: limits.map((l) => ({ ...l, price: over && l.metric === "min_stability" ? (metric === "mass" ? 0.02 : 45) : null })),
  };
}

export const studyRow = ({ designs, best, objective }: Study, i: number): MetricsRow => ({ iteration: i + 1, designs: designs.length, usable: designs.filter((d) => d.usable).length / designs.length, [objective.metric]: designs[best]!.metrics[objective.metric]! });

export const studySummary = ({ designs, best, objective: { metric }, variables, finished }: Study) => ({
  variables: Object.fromEntries(variables.map(({ path }, i) => [path, { before: designs[0]!.values[i], after: designs[best]!.values[i] }])),
  metrics: { [metric]: { before: designs[0]!.metrics[metric], after: designs[best]!.metrics[metric] } }, usable: designs[best]!.usable, designs: designs.length, finished,
});
