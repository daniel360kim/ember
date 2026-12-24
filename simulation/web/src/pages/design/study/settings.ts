import { useMemo } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { EnvironmentSpec, LaunchSpec, OptimizationSpec, VehicleSpec } from "../../../api/specs";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { isSteered } from "../../../domain/controllers";
import { useVehicle } from "../../../state/vehicle";
import { useSetup as useFlight } from "../../fly/page";
import { typeOf } from "../kinds";
import { componentAt } from "../places";
import { LIMITS, OBJECTIVES, STEERED, type LimitKind, type Objective } from "./metrics";
import type { StudyConfig } from "./study";
import { boundsProblem, dimensionAt, foundAgain, pathOf, proposedChoice, toKeep, type Choice, type Chosen } from "./variables";

/** What a study is asked, and what it is asked at first. */

export interface Conditions {
  environment: EnvironmentSpec;
  launch: LaunchSpec;
}

export interface StudySettings {
  /** What may change; null for what is proposed. */
  choices: Choice[] | null;
  objective: Objective;
  /** Apogee to aim for, m. */
  target: number | null;
  /** Limits that somebody has set, by their key; the others are as proposed. */
  limits: Record<string, { on: boolean; value?: number | null }>;
  /** Weather and launch of an earlier study that is repeated; null for those of the Fly page. */
  conditions: Conditions | null;
  population: number;
  iterations: number;
  name: string;
}

export const FIRST_SETTINGS: StudySettings = { choices: null, objective: "maximize_apogee", target: null, limits: {}, conditions: null, population: 16, iterations: 25, name: "" };

/** Choices that are kept between visits. */
interface Kept {
  /** By vehicle. */
  settings: Record<string, StudySettings>;
  /** Parts of the form that somebody has opened or closed. */
  open: Record<string, boolean>;
}

interface StudyState extends Kept {
  /** What the server refused about the last study, by path. */
  refused: FieldError[];
  /** A design that is looked at instead of the best one of its study. */
  picked: { run: string; number: number } | null;
}

export const useStudies = create<StudyState>()(
  persist((): StudyState => ({ settings: {}, open: {}, refused: [], picked: null }), { name: "ember-studio.studies", version: 1, partialize: ({ settings, open }): Kept => ({ settings, open }) }),
);

/** Number of the design of a study that somebody has picked to look at; null for the best one. */
export const usePicked = (run: string): number | null => useStudies((s) => (s.picked?.run === run ? s.picked.number : null));

export function pick(run: string, number: number | null): void {
  useStudies.setState({ picked: number === null ? null : { run, number } });
}

/** Settings of a vehicle that has no file yet. */
const UNSAVED = "\0unsaved";

const currentKey = (): string => useVehicle.getState().id ?? UNSAVED;

export function changeStudy(changes: Partial<StudySettings>): void {
  useStudies.setState((s) => ({ settings: { ...s.settings, [currentKey()]: { ...(s.settings[currentKey()] ?? FIRST_SETTINGS), ...changes } }, refused: [] }));
}

// --- limits -------------------------------------------------------------------------------------------------

export interface Limit {
  kind: LimitKind;
  on: boolean;
  value: number | null;
}

const slows = (vehicle: VehicleSpec): boolean => vehicle.stages.some((stage) => stage.parts.some((part) => part.type === "parachute" || part.type === "streamer"));

/** Limits that make sense for this goal, rocket and launch. Those that nearly every rocket should keep are on at first. */
export function limitsOf({ limits: set, objective }: Pick<StudySettings, "limits" | "objective">, vehicle: VehicleSpec, analysis: Analysis | null, launch: LaunchSpec, chosen: readonly Chosen[]): Limit[] {
  const steered = isSteered(vehicle);
  const varied = chosen.some(({ dimension }) => ["parachute", "streamer"].includes(typeOf(componentAt(vehicle, dimension.component)!)));
  const proposed: Record<string, boolean> = { "min_stability.low": !steered, "rail_exit_speed.low": !steered, "landing_speed.high": varied };
  const fits: Record<string, boolean> = { "rail_exit_speed.low": launch.mode === "rail", "landing_speed.high": slows(vehicle), "max_stability.high": !steered, "nozzle_use.high": steered };
  const kinds = LIMITS.filter(({ key, metric }) => (fits[key] ?? true) && metric !== OBJECTIVES[objective].metric);
  const first = ({ key }: LimitKind) => Number(steered && STEERED.includes(key));
  return kinds.sort((a, b) => first(b) - first(a)).map((kind) => {
    const value = kind.first(analysis, steered) ?? null;
    return { kind, on: proposed[kind.key] ?? false, value: value && Number(value.toPrecision(3)), ...set[kind.key] };
  });
}

// --- the whole -----------------------------------------------------------------------------------------------

export interface StudySetup {
  settings: StudySettings;
  chosen: Chosen[];
  limits: Limit[];
  conditions: Conditions;
  /** Name while nobody has given it one. */
  suggestion: string;
}

/** All designs shall fly in the same air, and none win because a gust suited it. So the weather of a mission is taken without turbulence. */
export const calm = ({ environment, launch }: Conditions): Conditions => ({ environment: { ...environment, turbulence: { ...environment.turbulence, model: "none" } }, launch });

/** The question as it stands for the open vehicle; null until its schema is known. */
export function useStudySetup(vehicle: VehicleSpec, schema: JsonSchema): StudySetup | null {
  const key = useVehicle((s) => s.id ?? UNSAVED);
  const analysis = useVehicle((s) => s.analysis);
  const settings = useStudies((s) => s.settings[key]) ?? FIRST_SETTINGS;
  const mission = useFlight()?.mission ?? null;
  return useMemo(() => {
    if (!mission) return null;
    const conditions = settings.conditions ?? calm(mission);
    const chosen = settings.choices ? foundAgain(vehicle, schema, settings.choices) : proposedChoice(vehicle, schema, settings.objective);
    const limits = limitsOf(settings, vehicle, analysis, conditions.launch, chosen);
    return { settings, chosen, limits, conditions, suggestion: suggestedName(vehicle.name, settings) };
  }, [vehicle, schema, settings, analysis, mission]);
}

const suggestedName = (vehicle: string, { objective, target }: StudySettings): string =>
  `${vehicle}, ${objective === "target_apogee" ? `apogee of ${target ?? "?"} m` : OBJECTIVES[objective].label.toLowerCase()}`;

/** Why a study cannot start. */
export function problemOf(vehicle: VehicleSpec, { settings, chosen, limits }: Pick<StudySetup, "settings" | "chosen" | "limits">): string | null {
  if (vehicle.stages.every((stage) => stage.motors.length === 0)) return "The vehicle has no motor";
  if (chosen.length === 0) return "Tick at least one dimension";
  if (settings.objective === "target_apogee" && !settings.target) return "Say which apogee to aim for";
  const open = limits.find((l) => l.on && l.value === null);
  if (open) return `Say how much ${open.kind.label.toLowerCase()} is allowed`;
  return chosen.map(boundsProblem).find((problem) => problem !== null) ?? null;
}

export function configOf({ settings, chosen, limits, conditions, suggestion }: StudySetup): Omit<OptimizationSpec, "vehicle" | "seed"> {
  const { name, objective, target, population, iterations } = settings;
  return {
    name: name.trim() || suggestion, ...conditions, objective, target: objective === "target_apogee" ? target : null, population, iterations,
    variables: chosen.map(({ dimension, low, high }) => ({ path: pathOf(dimension), low, high })),
    constraints: limits.filter((l) => l.on).map(({ kind: { metric, side }, value }) => ({ metric, low: null, high: null, [side]: value })),
  };
}

const COMPONENT = /^(stages\.\d+\.(?:body|parts)\.\d+)\.(.+)$/;

/** The settings of an earlier study, to go on from. What is no dimension of a component can only be varied from a file. */
export function settingsFrom({ vehicle, variables, objective, target, constraints, environment, launch, population, iterations }: StudyConfig, schema: JsonSchema): StudySettings {
  const chosen = variables.flatMap(({ path, low, high }): Chosen[] => {
    const [, component, field] = COMPONENT.exec(path) ?? [];
    const dimension = component && field ? dimensionAt(vehicle, schema, component, field) : null;
    return dimension ? [{ dimension, low, high }] : [];
  });
  const asked = ({ metric, side }: LimitKind) => constraints.find((c) => c.metric === metric && c[side] !== null)?.[side] ?? null;
  return {
    choices: chosen.map((c) => toKeep(vehicle, c)), objective, target, conditions: { environment, launch }, population, iterations, name: "",
    limits: Object.fromEntries(LIMITS.map((kind) => [kind.key, asked(kind) === null ? { on: false } : { on: true, value: asked(kind) }])),
  };
}
