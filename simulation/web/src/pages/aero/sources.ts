import { useEffect, useMemo } from "react";
import { api } from "../../api/client";
import type { AeroSample } from "../../api/types";
import { assignSlots, slotColors, type Slots } from "../../domain/slots";
import { setIn } from "../../lib/path";
import { useVehicle, vehicle } from "../../state/vehicle";
import { toast } from "../../ui";
import type { Source } from "./curves";
import { refreshDatabases, type FlowRun } from "./data";
import { setPage, usePage } from "./page";
import { SOURCE_COLORS } from "./readings";

/** Which runs belong to the vehicle, which are drawn, and which one it flies with. */

/** Whether a run was made for the shape on screen. When its shape is not known the name decides; a run that is only just there was made for it. */
export const fitsShape = ({ found }: FlowRun, shape: string | undefined, name: string | undefined): boolean =>
  found === null || (found.geometry ? found.geometry === shape : found.vehicle === name);

/** Id of the database a vehicle refers to: its file name, which for the result of a run is the id of the run. */
export function databaseId(file: string | null | undefined): string | null {
  if (!file) return null;
  const inRun = /([^\\/]+)[\\/]artifacts[\\/]database\.json$/.exec(file);
  return inRun?.[1] ?? file.split(/[\\/]/).at(-1)!.replace(/\.json$/i, "");
}

/** What to call a database whose run is gone: the part of a run id that somebody chose. */
export const databaseLabel = (id: string): string => /^\d{8}-\d{6}-(.+)-[0-9a-f]{4}$/.exec(id)?.[1] ?? id;

/** The runs to draw when nobody has chosen: the newest ones made for this shape. */
export const newestSources = (runs: readonly FlowRun[], shape: string | undefined, name: string | undefined): string[] =>
  runs.filter((run) => run.found && run.found.samples.length > 0 && fitsShape(run, shape, name)).slice(0, SOURCE_COLORS.length).map((run) => run.info.id);

/** Slots after a change of what is drawn. Everything keeps its colour, what does not exist any more goes, and of the rest the oldest chooses first. */
export function nextSlots(slots: Slots, picked: boolean, runs: readonly FlowRun[], shape: string | undefined, name: string | undefined): Slots {
  const existing = new Set(runs.map((r) => r.info.id));
  const wanted = picked ? slots.filter((id) => existing.has(id)) : newestSources(runs, shape, name);
  return assignSlots(slots, new Set(wanted.toReversed())) ?? slots;
}

/** The runs drawn in the charts, with their colours. */
export function useSources(runs: readonly FlowRun[]): { sources: Source[]; colors: ReadonlyMap<string, string> } {
  const { slots, picked } = usePage();
  const shape = useVehicle((s) => s.analysis?.geometry);
  const name = useVehicle((s) => s.draft?.name);
  const next = nextSlots(slots, picked, runs, shape, name);
  const key = next.join();
  useEffect(() => {
    if (key !== usePage.getState().slots.join()) setPage({ slots: next });
  }, [key]);
  return useMemo(() => {
    const colors = slotColors(next, SOURCE_COLORS);
    const sources = runs.flatMap(({ info, found }): Source[] => (colors.has(info.id) && found ? [{ id: info.id, name: info.name, color: colors.get(info.id)!, samples: found.samples }] : []));
    return { sources, colors };
  }, [key, runs]);
}

/** Draws a run in the charts, or stops doing so. */
export function toggleSource(id: string, on: boolean): void {
  const { slots } = usePage.getState();
  const wanted = new Set(slots.filter(Boolean));
  if (on) wanted.add(id);
  else wanted.delete(id);
  if (wanted.size > SOURCE_COLORS.length) toast.info(`Up to ${SOURCE_COLORS.length} runs can be drawn at once`);
  else setPage({ slots: assignSlots(slots, wanted)!, picked: true });
}

// --- the database of the vehicle ------------------------------------------------------------------

/** What samples do to the flight model when it uses them. */
export function effectOf(samples: readonly AeroSample[]): string {
  if (!samples.some((s) => s.viscous)) return "Corrects the normal force and where it acts. Friction and separation are not in these samples, so the flight model adds its own and lies off them.";
  const axial = samples.some((s) => s.viscous && s.ca !== null);
  const normal = samples.some((s) => s.cn_alpha !== null);
  return axial && normal ? "Corrects all forces." : axial ? "Corrects the axial force." : "Corrects the normal force and where it acts.";
}

/** Makes the vehicle fly with a database file, or with the built-in model alone. An edit like any other: it can be undone and has to be saved. */
export function flyWith(file: string | null): void {
  const { draft } = useVehicle.getState();
  if (draft) vehicle.edit(setIn(draft, ["aero", "database"], file), "aero.database");
}

/** Copies the result of a run to the workspace and makes the vehicle fly with it. Resolves to whether that worked. */
export async function flyWithRun(run: string): Promise<boolean> {
  try {
    const { file } = await api.aero.keep(run);
    refreshDatabases();
    flyWith(file);
    return true;
  } catch (error) {
    toast.error("The result could not be used", error);
    return false;
  }
}
