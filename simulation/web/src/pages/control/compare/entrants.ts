import type { EvaluationSpec } from "../../../api/specs";
import type { ControllerSpec, JsonSchema, ParameterInfo, RunInfo } from "../../../api/types";
import type { SavedDesign } from "../../../domain/controllers";
import { emptyValue, modelShape } from "../../../form/schema";
import { equal } from "../../../lib/equal";
import { dispersionsOf, environmentOf, launchOf, type Conditions } from "../conditions";
import { designText, KINDS, kindName, switchKind } from "../design/kinds";
import type { Design } from "../page";

/** Who takes part in a comparison. */

export interface Entrant {
  /** "present", "again:<number>", "file:<id>", "run:<id>" or "standard:<kind>". */
  id: string;
  name: string;
  /** What it is, next to its name, unless that says it. */
  about: string;
  controller: ControllerSpec;
  /** Null for the one that all share. */
  estimator: Design["estimator"] | null;
}

export interface EntrantGroup {
  title: string;
  entrants: Entrant[];
}

export const PRESENT_ENTRANT = "present";

/** Kinds that need nothing but a rocket. MPPI is left out, because a comparison with it takes hours. */
const STANDARD = ["pid", "pid-scheduled", "lqr", "indi", "mpc", "firmware"];
/** Trainings offered, the newest first. */
const RECENT = 5;

/** Everybody who could take part. `schema`: of a mission. `again`: an earlier comparison to repeat. */
export function entrantsFor(schema: JsonSchema, design: Design, saved: readonly SavedDesign[], trainings: readonly RunInfo[], again: CompareSettings["again"] = null): EntrantGroup[] {
  const plain = emptyValue(modelShape(schema, "PidSpec")) as ControllerSpec;
  const standard = STANDARD.map((id) => KINDS.find((k) => k.id === id)!).map((kind): Entrant => ({ id: `standard:${kind.id}`, name: kind.name, about: kind.type === "firmware" ? "its steering only" : "", controller: switchKind(schema, kind, plain), estimator: null }));
  const trained = trainings.filter((run) => run.status !== "queued" && run.status !== "failed").slice(0, RECENT);
  const groups: EntrantGroup[] = [
    { title: "On the left", entrants: [{ id: PRESENT_ENTRANT, name: designText(design.controller), about: "as it is now", controller: design.controller, estimator: null }] },
    { title: `From ${again?.name}`, entrants: (again?.contenders ?? []).map(({ name, controller, estimator }, i) => ({ id: `again:${i}`, name, about: kindName(controller) === name ? "" : kindName(controller), controller, estimator })) },
    { title: "Kept", entrants: saved.map((s) => ({ id: `file:${s.id}`, name: s.name, about: kindName(s.controller), controller: s.controller, estimator: s.estimator })) },
    { title: "Trained policies", entrants: trained.map((run): Entrant => ({ id: `run:${run.id}`, name: run.name, about: "policy", controller: { type: "policy", checkpoint: run.id }, estimator: null })) },
    { title: "Others, with their usual settings", entrants: standard },
  ];
  return groups.filter((group) => group.entrants.length > 0);
}

/** The present one and the kept ones that differ from it, or an LQR when there is nothing else to compare with. */
export function usualChoice(groups: readonly EntrantGroup[], design: Design): string[] {
  const kept = groups.flatMap((g) => g.entrants).filter((e) => e.id.startsWith("file:") && !equal(e.controller, design.controller)).slice(0, 4).map((e) => e.id);
  return [PRESENT_ENTRANT, ...(kept.length > 0 ? kept : [design.controller.type === "lqr" ? "standard:pid" : "standard:lqr"])];
}

type Contenders = EvaluationSpec["contenders"];

export interface CompareSettings {
  /** An earlier comparison whose contenders are offered once more. */
  again: { name: string; contenders: Contenders } | null;
  /** Ids of entrants; null for the usual ones. */
  chosen: string[] | null;
  flights: number;
  /** Largest tilt at ignition, and the one that counts as lost, deg. */
  tiltDeg: number;
  lostDeg: number;
  name: string;
}

export const FIRST_COMPARISON: CompareSettings = { again: null, chosen: null, flights: 200, tiltDeg: 3, lostDeg: 45, name: "" };

/** Contenders by unique names, because the results go by name. */
export function contendersOf(chosen: readonly Entrant[]): Contenders {
  const taken = new Set<string>();
  return chosen.map(({ name: wanted, controller, estimator }) => {
    let name = wanted;
    for (let n = 2; taken.has(name); n++) name = `${wanted} (${n})`;
    taken.add(name);
    return { name, controller, estimator };
  });
}

/** The settings with which a comparison can be flown once more. */
export function repeated({ name, contenders, estimator, flights, initial_tilt_deg: tiltDeg, max_tilt_deg: lostDeg }: EvaluationSpec): CompareSettings {
  return { again: { name, contenders: contenders.map((c) => ({ ...c, estimator: c.estimator ?? estimator })) }, chosen: contenders.map((_, i) => `again:${i}`), flights, tiltDeg, lostDeg, name: "" };
}

/** `schema`: of a comparison. */
export function compareConfig(settings: CompareSettings, chosen: readonly Entrant[], design: Design, conditions: Conditions, schema: JsonSchema, parameters: readonly ParameterInfo[]): Omit<EvaluationSpec, "vehicle" | "guidance"> {
  return {
    name: settings.name.trim() || comparisonName(chosen), environment: environmentOf(conditions, schema), launch: launchOf(conditions, schema), estimator: design.estimator, contenders: contendersOf(chosen),
    dispersions: dispersionsOf(conditions, design, parameters), flights: settings.flights, initial_tilt_deg: settings.tiltDeg, max_tilt_deg: settings.lostDeg, seed: 0,
  };
}

/** "PID 0.8 0.1 0.15 against LQR and 2 more" */
export function comparisonName(chosen: readonly Entrant[]): string {
  const [first, second, ...more] = chosen.map((e) => e.name);
  return second ? `${first} against ${second}${more.length > 0 ? ` and ${more.length} more` : ""}` : `${first ?? "Nobody"} alone`;
}
