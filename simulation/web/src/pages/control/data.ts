import { useMemo } from "react";
import { api } from "../../api/client";
import type { MissionSpec } from "../../api/specs";
import type { LoopAnalysis } from "../../api/types";
import { useSavedDesigns } from "../../domain/controllers";
import { MAIN_COLOR, otherColors, useOverlay } from "../../domain/overlay";
import { Flight } from "../../state/flights";
import { useInStep } from "../../state/query";
import { identity, useVehicle } from "../../state/vehicle";
import { usePage, type Design } from "./page";

/** Server data of this page. */

/** A controller drawn in the charts: the one being worked on, or a saved one laid over it. */
export interface Drawn {
  id: string;
  name: string;
  color: string;
  design: Design;
}

/** Id of the one being worked on. No file is called like this. */
const PRESENT = "\0present";

/** What is on screen: the present design first, then the saved ones that are ticked, each in its colour. */
export function useDrawn(design: Design, name: string): Drawn[] {
  const { slots } = useOverlay();
  const saved = useSavedDesigns();
  return useMemo(() => {
    const colors = otherColors(slots);
    const others = slots.flatMap((id) => saved.find((s) => s.id === id) ?? []);
    return [{ id: PRESENT, name, color: MAIN_COLOR, design }, ...others.map(({ id, name: label, controller, estimator }) => ({ id, name: label, color: colors.get(id)!, design: { controller, estimator } }))];
  }, [slots, saved, design, name]);
}

/**
 * Changes when other controllers are on screen, or in other colours. The present one gets another name with every step of a
 * slider, but charts need not be drawn again before there is something new to show: then its name is up to date as well.
 */
const lookOf = (drawn: readonly Drawn[]): string => drawn.map(({ id, name, color }, i) => [id, color, i > 0 && name].join("\n")).join("\n\n");

// --- stability ------------------------------------------------------------------------------------------

/** Whether there is anything to fly: a policy has to come from somewhere. */
export const canSteer = ({ controller }: Design): boolean => controller.type !== "none" && !(controller.type === "policy" && !controller.checkpoint);

/** Earlier answers may stand in for new ones while a gain is dragged, but not those of another controller or of another rocket. */
const ownerOf = (vehicle: string | null, drawn: Drawn | undefined): string => `${vehicle} ${drawn?.id} ${drawn?.design.controller.type}`;

export interface LoopView {
  data: LoopAnalysis | null;
  error: Error | null;
  /** It is about earlier gains; the answer for the present ones is on its way. */
  stale: boolean;
}

/** The stability of a loop, following gains that are being dragged. `time`: the instant in detail, null for the worst one. */
export function useLoop(drawn: Drawn | undefined, time: number | null): LoopView {
  const vehicle = useVehicle((s) => s.draft);
  const key = vehicle && drawn && canSteer(drawn.design) ? `loop:${identity(vehicle)}:${JSON.stringify(drawn.design)}:${time ?? ""}` : null;
  return useInStep(key, () => api.control.analyze({ vehicle: vehicle!, ...drawn!.design, ...(time !== null && { time }) }), ownerOf(useVehicle.getState().id, drawn));
}

export interface AnalysedLoop {
  drawn: Drawn;
  analysis: LoopAnalysis;
}

/**
 * The loop of the present controller, and those of all on screen as far as they are known, that one first. The others are
 * looked at in the same instant. Hooks have to be called equally often, hence one call per possible one.
 */
export function useLoops(drawn: readonly Drawn[], time: number | null): { present: LoopView; loops: AnalysedLoop[] } {
  const present = useLoop(drawn[0], time);
  const same = present.data?.time ?? time;
  const answers = [present, useLoop(drawn[1], same), useLoop(drawn[2], same), useLoop(drawn[3], same), useLoop(drawn[4], same), useLoop(drawn[5], same)].map((view) => view.data);
  const loops = useMemo(() => answers.flatMap((analysis, i) => (analysis && drawn[i] ? [{ drawn: drawn[i], analysis }] : [])), [lookOf(drawn), ...answers]);
  return { present, loops };
}

// --- quick flights -----------------------------------------------------------------------------------------

/** A quick flight of one controller on screen. */
export interface Trial {
  drawn: Drawn;
  /** Null until there is one. */
  flight: Flight | null;
  error: Error | null;
  /** A flight with the present settings is on its way. */
  stale: boolean;
  /** Takes too long to be flown with every change. */
  slow: boolean;
  /** Flies such a one; null for the others, and once it was asked for. */
  start: (() => void) | null;
}

/** MPPI flies hundreds of short flights in its head for every step of a real one. */
const isSlow = ({ controller }: Design): boolean => controller.type === "mppi";

/** Flies a mission as soon as it changes, one at a time. */
function useTrial(drawn: Drawn | undefined, missionFor: ((design: Design) => MissionSpec) | null): Trial | null {
  const vehicle = useVehicle((s) => s.id);
  const mission = useMemo(() => (drawn && missionFor && canSteer(drawn.design) ? missionFor(drawn.design) : null), [drawn, missionFor]);
  const key = useMemo(() => mission && `trial:${JSON.stringify(mission)}`, [mission]);
  const waits = usePage((s) => drawn !== undefined && isSlow(drawn.design) && key !== null && !s.slow.includes(key));
  const { data, error, stale } = useInStep(waits ? null : key, async () => new Flight(await api.control.tryOut(mission!)), ownerOf(vehicle, drawn));
  return useMemo(
    () => (drawn ? { drawn, flight: data, error, stale: stale && !waits, slow: isSlow(drawn.design), start: waits ? () => usePage.setState((s) => ({ slow: [...s.slow, key!] })) : null } : null),
    [drawn, data, error, stale, waits, key],
  );
}

/** A quick flight that has been computed. */
export interface Tried {
  drawn: Drawn;
  flight: Flight;
}

/** The same kick for every controller on screen, the present one first. `tried`: those that have flown. */
export function useTrials(drawn: readonly Drawn[], missionFor: ((design: Design) => MissionSpec) | null): { trials: Trial[]; tried: Tried[] } {
  const trials = [useTrial(drawn[0], missionFor), useTrial(drawn[1], missionFor), useTrial(drawn[2], missionFor), useTrial(drawn[3], missionFor), useTrial(drawn[4], missionFor), useTrial(drawn[5], missionFor)];
  const flights = trials.map((t) => t?.flight ?? null);
  const tried = useMemo(() => flights.flatMap((flight, i) => (flight ? [{ drawn: drawn[i]!, flight }] : [])), [lookOf(drawn), ...flights]);
  return { trials: trials.filter((t) => t !== null), tried };
}
