import type { EnvironmentSpec } from "../api/specs";
import type { JsonSchema } from "../api/types";
import { shapeOf, variantOf, type Shape } from "../form/schema";
import { differences } from "../lib/diff";
import { formatQuantity, humanize } from "../lib/format";
import { placeName } from "../lib/path";
import type { UnitMeta } from "../lib/units";
import { sourceOf } from "./weather";

/** One setting that two missions or two trainings do not have in common, in words. */
export interface Change {
  path: string;
  /** "wind", "Kp" */
  name: string;
  /** Null for a value that cannot be said in a word, such as the levels of a sounding. */
  before: string | null;
  after: string | null;
}

/** Names that say more than the path does. */
const NAMES: Record<string, string> = {
  "controller.type": "controller", "controller.schedule": "gains", "estimator.type": "filter", "guidance.type": "guidance", "environment.wind.model": "wind profile", "environment.wind.speed": "wind",
  "environment.wind.from_deg": "wind from", "environment.turbulence.model": "turbulence model", "environment.turbulence.intensity": "turbulence", "launch.mode": "launch",
  "launch.rail_length": "guide", "launch.elevation_deg": "launch elevation", "launch.azimuth_deg": "launch towards", "launch.height": "tail above ground",
  "environment.atmosphere.model": "air", "environment.atmosphere.ground_temperature": "temperature", "environment.atmosphere.ground_pressure": "pressure", "environment.atmosphere.relative_humidity": "humidity",
  "algorithm.type": "algorithm", "task.type": "task", "task.start": "starts", "task.initial_tilt_deg": "initial tilt", "policy.type": "network", "policy.hidden": "hidden layers", "policy.action": "output", "policy.history": "steps seen", "algorithm.learning_rate": "step size",
  "algorithm.actor_lr": "step size", "algorithm.horizon": "window", num_envs: "rockets", max_env_steps: "step limit", sim_dt: "physics step",
  iterations: "iterations", randomization_ramp: "ramp", max_minutes: "time limit", eval_every: "evaluations every", eval_episodes: "evaluation flights", snapshot_envs: "recorded rockets",
};

/** Words for choices whose own names are those of formulas. */
const WORDS: Record<string, Record<string, string>> = {
  "environment.wind.model": { constant: "uniform", power_law: "sheared", log: "sheared, log law" }, "environment.atmosphere.model": { offset: "as measured" },
  "controller.schedule": { none: "fixed", authority: "following the thrust" },
};

/** Shares are said in percent. The schema knows them as plain numbers. */
const PERCENT: UnitMeta = { unit: "", display_unit: "%", display_scale: 100 };
const SHARES = new Set(["environment.turbulence.intensity", "environment.atmosphere.relative_humidity"]);

/** Lists and tables that count as one setting. */
const WHOLE = [
  ["environment.gusts", "gusts"], ["dispersions", "spreads"], ["guidance.profile", "attitude schedule"], ["simulation", "numerics"],
  ["randomization", "spreads"], ["task.guidance.profile", "attitude schedule"], ["policy.observations", "observations"], ["policy.residual_base", "controller to correct"], ["algorithm.expert", "expert"], ["init_from", "first policy"],
] as const;

/** What matters most comes first; the rest follows in the order of the schema. */
const ORDER = ["algorithm", "policy", "task", "controller", "guidance", "estimator", "vehicle", "randomization", "num_envs", "iterations", "environment", "launch"];
const rank = ({ path }: Change): number => (ORDER.indexOf(path.split(".")[0]!) + ORDER.length + 1) % (ORDER.length + 1);

/** Containers whose name adds nothing. */
const OBVIOUS = new Set(["environment", "controller", "launch", "algorithm", "policy", "task"]);

const weatherOf = (mission: { environment?: EnvironmentSpec }): string => (!mission.environment || sourceOf(mission.environment) === "hand" ? "set by hand" : `from a ${sourceOf(mission.environment)}`);

/** Without turbulence its model and strength are of no interest, and with some only the strength is. */
function calmed(mission: { environment?: EnvironmentSpec }): object {
  const { environment } = mission;
  return environment?.turbulence?.model === "none" ? { ...mission, environment: { ...environment, turbulence: { ...environment.turbulence, model: "dryden", intensity: 0 } } } : mission;
}

/** Names that make no difference by themselves: the time decides which forecast is loaded, and is part of what was loaded. */
const NO_MATTER = ["name", "environment.datetime", "environment.atmosphere.source"];

/** Settings in which `after` differs from `before`, both documents of the schema; `vehicle` inside them is compared as well. */
export function changesBetween(schema: JsonSchema, before: object, after: object): Change[] {
  const found = new Map<string, Change>();
  const [earlier, weather] = [weatherOf(before), weatherOf(after)];
  const calm = (after as { environment?: EnvironmentSpec }).environment?.wind.model === "none";
  for (const { path, values } of differences([calmed(before), calmed(after)], NO_MATTER)) {
    if (/^environment\.(atmosphere|wind)\./.test(path) && weather !== "set by hand") {
      found.set("environment.atmosphere", { path: "environment.atmosphere", name: "weather", before: earlier, after: weather });
      continue;
    }
    // Left over from an import, to go back to. Nobody flies in it.
    if (path.startsWith("environment.atmosphere.profile")) continue;
    if (calm && path.startsWith("environment.wind.") && path !== "environment.wind.model") continue;
    const whole = WHOLE.find(([root]) => path === root || path.startsWith(`${root}.`));
    if (whole) found.set(whole[0], { path: whole[0], name: whole[1], before: null, after: null });
    else if (path.startsWith("vehicle.")) found.set(path, { path, name: placeName((after as { vehicle?: unknown }).vehicle ?? null, path.slice(8)) || path, before: plain(values[0]), after: plain(values[1]) });
    else {
      const meta = SHARES.has(path) ? PERCENT : unitAt(shapeOf(schema), after, path.split(".")) ?? unitAt(shapeOf(schema), before, path.split(".")) ?? {};
      const [old, now] = values.map((value) => WORDS[path]?.[String(value)] ?? worded(value, meta)) as [string, string];
      found.set(path, { path, name: NAMES[path] ?? nameOf(path), before: old, after: now });
    }
  }
  // Somewhere else is one change, and so is a correction of a single figure.
  const moved = [...found.keys()].filter((path) => path.startsWith("environment.site."));
  if (moved.length > 1) {
    moved.forEach((path) => found.delete(path));
    found.set("environment.site", { path: "environment.site", name: "site", before: null, after: null });
  }
  // Another controller or algorithm brings settings of its own; that they are new goes without saying. All networks have the same ones.
  const switched = [...found.keys()].filter((path) => path.endsWith(".type") && path !== "policy.type").map((path) => path.slice(0, -4));
  return [...found.values()].filter(({ path }) => !switched.some((root) => path.startsWith(root) && path !== `${root}type`)).sort((a, b) => rank(a) - rank(b));
}

/** "wind 4 m/s, Kp 1.2": what is different about `after`. */
export function changesText(changes: readonly Change[], most = 3): string {
  const shown = changes.slice(0, most).map(({ name, after }) => (after === null ? `other ${name}` : `${name} ${after}`));
  return [...shown, ...(changes.length > most ? [`${changes.length - most} more`] : [])].join(", ");
}

function nameOf(path: string): string {
  const parts = path.split(".").filter((part) => !OBVIOUS.has(part) && !/^\d+$/.test(part));
  // In the middle of a sentence only names like Kp and CP keep their capital letter.
  return parts.map((part) => humanize(part.replace(/_deg(_s)?$|_hz$/, "")).replace(/^[A-Z](?=[a-z]{2})/, (first) => first.toLowerCase())).join(" ");
}

const ICE = 273.15;

function worded(value: unknown, meta: UnitMeta): string {
  if (typeof value === "number") return meta.unit === "K" ? formatQuantity(value - ICE, { unit: "°C" }, 3) : formatQuantity(value, meta, 3);
  return plain(value);
}

function plain(value: unknown): string {
  if (value === undefined || value === null) return "none";
  if (typeof value === "boolean") return value ? "on" : "off";
  if (typeof value === "number") return String(Number(value.toPrecision(4)));
  if (Array.isArray(value) && value.every((v) => typeof v === "number")) return value.join("-") || "none";
  if (typeof value !== "string") return JSON.stringify(value);
  return humanize(value).replace(/^[A-Z](?=[a-z])/, (first) => first.toLowerCase());
}

/** Unit of the number at a path; null when the document has no such place. */
function unitAt(shape: Shape, value: unknown, path: readonly string[]): UnitMeta | null {
  let node: Shape | undefined = shape;
  let v = value;
  for (const key of path) {
    if (node?.kind === "union") node = variantOf(node, v)?.shape;
    if (node?.kind !== "object" || v === null || typeof v !== "object") return null;
    node = node.fields.find((f) => f.name === key)?.shape;
    v = (v as Record<string, unknown>)[key];
  }
  return node?.kind === "number" ? node.meta : null;
}
