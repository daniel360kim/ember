import { api } from "../../../api/client";
import type { DesignConstraint, OptimizationSpec, VehicleSpec } from "../../../api/specs";
import type { Analysis, Note, RunInfo } from "../../../api/types";
import { notesFrom } from "../../../domain/notes";
import { decimalsFor, formatFixed, plural, sentence } from "../../../lib/format";
import { displayUnit, unitLabel, type UnitMeta } from "../../../lib/units";
import type { Query } from "../../../state/query";
import { useGrowing } from "../../../state/runs";
import { METRICS, metricText, OBJECTIVES, sideText, type Metric, type Objective, type Side } from "./metrics";
import { withValues } from "./variables";

/** What a study has tried and what came out. */

export type StudyConfig = OptimizationSpec & { vehicle: VehicleSpec };

/** A design that was built and flown. */
export interface Design {
  /** 0 is the vehicle as it was. */
  iteration: number;
  /** Of the variables, SI. */
  values: number[];
  metrics: Partial<Record<Metric, number>>;
  /** Keeps all limits. */
  usable: boolean;
  /** Why it could not be built or flown; empty if it could. */
  problem: string;
}

export interface StudyVariable extends UnitMeta {
  path: string;
  /** "fins span" */
  label: string;
  low: number;
  high: number;
}

export interface StudyLimit extends Partial<Record<Side, number>> {
  metric: DesignConstraint["metric"];
  /** What the goal gains when the limit gives way by one unit of its metric; null while that is not known. */
  price: number | null;
}

/** Contents of artifacts/designs.json; Study.report in ember_sim/optimize/design.py describes them. */
export interface Study {
  objective: { name: Objective; metric: Metric; target: number | null };
  variables: StudyVariable[];
  limits: StudyLimit[];
  /** In the order in which they were tried. The first one is the vehicle as it was. */
  designs: Design[];
  /** Number of the best one. */
  best: number;
  /** Change of every metric with each variable at the best design, SI; empty while the search goes on. */
  slopes: Partial<Record<Metric, (number | null)[]>>;
  /** Why the search ended, one of ENDS; empty while it goes on. */
  finished: string;
  notes: Note[];
}

const FILE = "designs.json";

/** What a study has found so far; null as long as there is nothing. */
export const useStudy = (run: RunInfo): Query<Study | null> =>
  useGrowing(`study:${run.id}`, run, async () => {
    const { artifacts } = await api.runs.get(run.id); // to ask for a file that is not there yet would count as an error
    if (!artifacts.includes(FILE)) return null;
    const study = JSON.parse(await api.runs.artifactText(run.id, FILE)) as Study;
    return { ...study, notes: notesFrom(study.notes) };
  });

/** A design of a study as a vehicle, with a name that tells it from the one it was made of. */
export function vehicleOf({ vehicle, name }: Pick<StudyConfig, "vehicle" | "name">, { variables, designs, best }: Pick<Study, "variables" | "designs" | "best">, number: number): VehicleSpec {
  const title = name.startsWith(vehicle.name) ? name : `${vehicle.name}, ${name}`;
  return { ...withValues(vehicle, variables, designs[number]!.values), name: number === best ? title : `${title}, design ${number}` };
}

// --- limits -------------------------------------------------------------------------------------------------

export const sideOf = (limit: StudyLimit): Side => (limit.low == null ? "high" : "low");
export const boundOf = (limit: StudyLimit): number => limit[sideOf(limit)]!;

/** "at least 1.5 cal" */
export const limitText = (limit: StudyLimit): string => `${sideText(sideOf(limit))} ${metricText(limit.metric, boundOf(limit), 3)}`;

/** How a design stands to a limit. It touches one when it has nothing worth mentioning to spare. */
export function stateOf(limit: StudyLimit, design: Design): "kept" | "touched" | "broken" | "unknown" {
  const value = design.metrics[limit.metric];
  if (value == null) return "unknown";
  const spare = sideOf(limit) === "low" ? value - boundOf(limit) : boundOf(limit) - value;
  return spare < 0 ? "broken" : spare < 0.2 * METRICS[limit.metric].step ? "touched" : "kept";
}

/** What the goal gains when a limit gives way by a step worth talking about: 4.5 m for 0.1 cal. Null if nothing. */
export function priceOf(limit: StudyLimit, metric: Metric): { step: string; gain: string } | null {
  const { step } = METRICS[limit.metric];
  const gain = (limit.price ?? 0) * step;
  return gain * displayUnit(METRICS[metric].meta).scale < 0.05 ? null : { step: metricText(limit.metric, step), gain: metricText(metric, gain, 2) };
}

/** Limits that cost something, the dearest first. */
const dearest = ({ limits, objective }: Study): StudyLimit[] =>
  limits.filter((l) => priceOf(l, objective.metric)).sort((a, b) => b.price! * METRICS[b.metric].step - a.price! * METRICS[a.metric].step);

/** "least stability: 0.1 cal less would take it 4.5 m higher" */
function offerText(limit: StudyLimit, { name, metric }: Study["objective"]): string {
  const { step, gain } = priceOf(limit, metric)!;
  return `${lower(METRICS[limit.metric].label)}: ${step} ${sideOf(limit) === "low" ? "less" : "more"} would ${OBJECTIVES[name].gain.replace("*", gain)}`;
}

// --- in words ------------------------------------------------------------------------------------------------

const lower = (text: string): string => text.charAt(0).toLowerCase() + text.slice(1);
export const upper = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/** Numbers of one kind with the same decimals, so that they can be compared: "60.0 mm", "42.5 mm". Whole numbers have none. */
export function alike(values: readonly (number | null | undefined)[], meta: UnitMeta, digits = 4): string[] {
  const { unit, scale } = displayUnit(meta);
  const shown = values.map((v) => (v == null ? null : v * scale));
  const whole = shown.every((v) => v === null || Math.abs(v - Math.round(v)) < 1e-6);
  const [decimals, label] = [whole ? 0 : decimalsFor(shown, digits), unitLabel(unit)];
  return shown.map((v) => (v === null ? formatFixed(v, 0) : `${formatFixed(v, decimals)}${label && label !== "°" ? " " : ""}${label}`));
}

/** Why a search ended, after "165 designs were tried", by the keys of ENDS in ember_sim/optimize/design.py. */
const ENDS: Record<string, string> = {
  settled: ", until nothing better was to be found.",
  target: ", until one met the target.",
  iterations: ". More rounds may find a better one.",
  stopped: " before the search was stopped.",
};

export interface Outcome {
  tone: "ok" | "warn" | "accent" | "neutral";
  title: string;
  text: string;
}

/** What a study has come to, and what keeps it from getting further. */
export function outcomeOf(study: Study, active: boolean): Outcome {
  const { objective, designs, best: number, limits, finished } = study;
  const { metric, target } = objective;
  const { more, less } = OBJECTIVES[objective.name];
  const [before, best] = [designs[0]!, designs[number]!];
  const [old, now] = [before.metrics[metric], best.metrics[metric]];
  const tried = plural(designs.length, "design");
  const going = active ? "accent" : "warn";
  if (now === undefined) return { tone: going, title: active ? "No design has flown yet" : "No design could be flown", text: best.problem || before.problem };
  if (!best.usable) {
    const missed = limits.filter((l) => stateOf(l, best) === "broken").map((l) => `${lower(METRICS[l.metric].label)} of ${metricText(l.metric, best.metrics[l.metric], 3)} instead of ${limitText(l)}`);
    return { tone: going, title: `No design keeps all limits${active ? " so far" : ""}`, text: missed.length > 0 ? `The closest of ${tried} has a ${missed.join(" and a ")}.` : best.problem };
  }
  const [was, is] = alike([old, now], METRICS[metric].meta, 3);
  if (active) return { tone: "accent", title: `${METRICS[metric].label} ${is} so far`, text: `The best of ${tried}.${old === undefined ? "" : ` The rocket as it is: ${was}.`}` };
  const ended = `${tried} were tried${ENDS[finished] ?? "."}`;
  if (number === 0) return { tone: "neutral", title: "The rocket as it is was the best", text: `Within these bounds and limits nothing does better. ${ended}` };
  const scores = designs.flatMap((d) => d.metrics[metric] ?? []);
  if (scores.length > 1 && Math.max(...scores) - Math.min(...scores) < 1e-4 * Math.abs(now)) {
    const goal = lower(METRICS[metric].label);
    return { tone: "warn", title: `None of this changes the ${goal}`, text: `All designs have ${is}. Vary other dimensions, or look for something else.` };
  }
  const difference = metricText(metric, Math.abs(now - (target ?? old ?? now)), 2);
  const title =
    objective.name === "target_apogee"
      ? Math.abs(now - target!) < Math.max(0.5, 1e-3 * target!) ? `On target, ${is}` : `${is}, ${difference} ${now < target! ? "short of" : "above"} the target`
      : old === undefined || Math.abs(now - old) < 1e-3 * Math.abs(now) ? `${METRICS[metric].label} ${is}` : `${difference} ${now > old ? more : less}, ${is} instead of ${was}`;
  const dear = dearest(study).map((l) => offerText(l, objective));
  const held = dear.length > 0 ? `What stops it is the limit on ${dear.join(", and that on ")}.` : limits.length > 0 && objective.name !== "target_apogee" ? "No limit stops it from getting better." : "";
  return { tone: "ok", title, text: [before.usable ? "" : "The rocket as it is does not keep the limits.", held, ended].filter(Boolean).join(" ") };
}

/** Fraction of its range that counts as the end of it. */
const EDGE = 0.002;

/** Keys of remarks of the server that are said here or in the headline, in other words. */
const SAID_ELSEWHERE = new Set(["edge", "limits"]);

/** What should be known about the best design besides its numbers. `pressing`: it asks for something to be done. */
export function remarksOf({ variables, designs, best, notes }: Study): { text: string; pressing: boolean } | null {
  const edges = variables.filter(({ low, high, unit }, i) => {
    const place = (designs[best]!.values[i]! - low) / (high - low);
    return unit !== "" && (place < EDGE || place > 1 - EDGE); // a number of fins has no unit, and is at an end more often than not
  });
  const names = edges.map((v) => v.label);
  const edge = names.length > 0 ? `${upper(names.join(" and "))} ended at the end of ${names.length > 1 ? "their ranges" : "the range"}. With more room there the design may get better.` : "";
  const others = notes.filter(({ key }) => !SAID_ELSEWHERE.has(key));
  const texts = [edge, ...others.map(({ text }) => `${sentence(text)}.`)].filter(Boolean);
  return texts.length > 0 ? { text: texts.join(" "), pressing: edge !== "" || others.some(({ key }) => key === "fixed") } : null;
}

/** Says which components reach past an end of a design, though they did not in the rocket as it was. The server does not check that. */
export function sticksOut(before: Pick<Analysis, "stations" | "length">, after: Pick<Analysis, "stations" | "length">): string | null {
  const past = ({ stations, length }: typeof before, name: string) => (stations[name] ? Math.max(-stations[name][0], stations[name][1] - length) : 0);
  const out = Object.keys(after.stations).filter((name) => past(after, name) > 1e-3 && past(before, name) <= 1e-3);
  const most = 1e3 * Math.max(...out.map((name) => past(after, name)));
  return out.length > 0 ? `${upper(out.join(" and "))} no longer fit${out.length > 1 ? "" : "s"} in: ${out.length > 1 ? "they reach" : "it reaches"} up to ${most.toFixed(0)} mm past the end of this rocket.` : null;
}

// --- comparing designs -----------------------------------------------------------------------------------------

/** Something that designs can be laid out by: a metric, a dimension that was varied, or the round of the search. */
export interface Axis {
  id: string;
  label: string;
  meta: UnitMeta;
  value: (design: Design) => number | null;
  /** Of the metric. */
  limit: StudyLimit | null;
}

export const ROUND = "round";

/** What a chart can have on its horizontal axis: the dearest limit comes first, then the dimension that matters most, and the round last. */
export function axesOf(study: Study): Axis[] {
  const metricAxis = (metric: Metric, limit: StudyLimit | null): Axis => ({ id: limit ? `${metric}.${sideOf(limit)}` : metric, label: METRICS[metric].label, meta: METRICS[metric].meta, value: (d) => d.metrics[metric] ?? null, limit });
  const dear = dearest(study);
  const limited = [...dear, ...study.limits.filter((l) => !dear.includes(l))];
  const effect = (i: number) => Math.abs(study.slopes[study.objective.metric]?.[i] ?? 0) * (study.variables[i]!.high - study.variables[i]!.low);
  const others = (Object.keys(METRICS) as Metric[]).filter((metric) => metric !== study.objective.metric && limited.every((l) => l.metric !== metric) && differs(study, metric));
  return [
    ...limited.map((l) => metricAxis(l.metric, l)),
    ...study.variables
      .map(({ label, ...meta }, i) => ({ i, axis: { id: `variable.${i}`, label: upper(label), meta, value: (d: Design) => d.values[i] ?? null, limit: null } }))
      .sort((a, b) => effect(b.i) - effect(a.i))
      .map(({ axis }) => axis),
    ...others.map((metric) => metricAxis(metric, null)),
    { id: ROUND, label: "Round", meta: {}, value: (d) => d.iteration, limit: null },
  ];
}

/** Whether designs differ in a metric by anything worth talking about. */
function differs({ designs }: Study, metric: Metric): boolean {
  const values = designs.flatMap((d) => d.metrics[metric] ?? []);
  return values.length > 1 && Math.max(...values) - Math.min(...values) > 0.2 * METRICS[metric].step;
}

type Line = { x: number[]; y: number[] };

/** Which of two values of the goal is better; negative if it is the first. */
const compared = ({ name, target }: Study["objective"], a: number, b: number): number =>
  name === "maximize_apogee" ? b - a : name === "target_apogee" ? Math.abs(a - target!) - Math.abs(b - target!) : a - b;

/**
 * The most that is to be had of the goal: along a limited metric for every value of it or better, and along the rounds of the
 * search so far, in steps and with designs that keep all limits. Null where such a line means nothing, as for a target: more of
 * something else costs nothing as long as it can be met.
 */
export function bestLine({ designs, objective }: Study, { id, value, limit }: Axis): Line | null {
  if (limit ? objective.name === "target_apogee" : id !== ROUND) return null;
  const strictness = limit && sideOf(limit) === "low" ? -1 : 1; // the hardest demand first
  const points = designs
    .filter((d) => !d.problem && (limit || d.usable))
    .flatMap((d) => (value(d) === null || d.metrics[objective.metric] === undefined ? [] : [{ x: value(d)!, y: d.metrics[objective.metric]! }]))
    .sort((a, b) => strictness * (a.x - b.x) || compared(objective, a.y, b.y));
  const line: { x: number; y: number }[] = [];
  for (const point of points) {
    const last = line.at(-1);
    if (last && compared(objective, point.y, last.y) >= 0) continue;
    if (last && !limit) line.push({ x: point.x, y: last.y });
    line.push(point);
  }
  if (!limit && line.length > 0) line.push({ x: designs.at(-1)!.iteration, y: line.at(-1)!.y });
  return line.length > 1 ? { x: line.map((p) => p.x), y: line.map((p) => p.y) } : null;
}

// --- for lists ---------------------------------------------------------------------------------------------------

/** What the list of runs knows about a study; see _summary in ember_sim/optimize/design.py. */
interface StudySummary {
  metrics: Partial<Record<Metric, { before: number | null; after: number | null }>>;
  usable: boolean;
}

/** "Apogee 607 to 661 m" */
export function summaryText(summary: Record<string, unknown>): string {
  const { metrics, usable } = summary as Partial<StudySummary>;
  const [first] = Object.entries(metrics ?? {}) as [Metric, { before: number | null; after: number | null }][];
  if (!first) return "";
  const [metric, { before, after }] = first;
  const [was, is] = alike([before, after], METRICS[metric].meta, 3);
  return `${METRICS[metric].label} ${before === null ? "" : `${was!.split(" ")[0]} to `}${is}${usable ? "" : ", limits missed"}`;
}

