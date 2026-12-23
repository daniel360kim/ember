import { useEffect, useMemo, useRef } from "react";
import { api } from "../../api/client";
import type { MissionSpec, VehicleSpec } from "../../api/specs";
import type { Analysis, FlightBatch, RunInfo } from "../../api/types";
import type { Container } from "../../api/emb1";
import { useQueryParam } from "../../app/router";
import { assignSlots, formatSlots, MOST_COMPARED, parseSlots, slotColors, type Slots } from "../../domain/slots";
import { SERIES } from "../../lib/theme";
import { useFlight, type Flight } from "../../state/flights";
import { invalidate, useLasting, useQuery, type Query } from "../../state/query";
import { isActive, useRun } from "../../state/runs";
import { loadMesh, type VehicleMesh } from "../../state/vehicle";
import { toast } from "../../ui";
import type { Drawn } from "./replay/charts";
import type { Flown } from "./replay/facts";

/** Server data of this page. */

// --- which flight ---------------------------------------------------------------------------------

/** One flight: the only one of a run, or one of a batch. */
export interface FlightRef {
  run: string;
  /** 0 is the nominal one. */
  n: number;
}

export const refText = ({ run, n }: FlightRef): string => (n === 0 ? run : `${run}:${n}`);

export function parseRef(text: string): FlightRef {
  const [run = "", n = "0"] = text.split(":");
  return { run, n: Number(n) || 0 };
}

/** Many flights, as far as is known before their configuration is loaded. */
export const isBatch = (info: Pick<RunInfo, "summary">): boolean => Number(info.summary.flights ?? 1) > 1;

/** "Atlas hop", or "Flight 17 of Atlas Monte Carlo". */
export function refName(info: Pick<RunInfo, "name" | "summary">, n: number): string {
  if (n > 0) return `Flight ${n} of ${info.name}`;
  return isBatch(info) ? `Nominal flight of ${info.name}` : info.name;
}

// --- a flight with everything that belongs to it ----------------------------------------------------

/** What a run was started with. Its vehicle is always inline. */
export const missionOf = (config: Record<string, unknown> | undefined): (MissionSpec & { vehicle: VehicleSpec }) | null => (config && typeof config.vehicle === "object" ? (config as unknown as MissionSpec & { vehicle: VehicleSpec }) : null);

/** Shape and stations of a vehicle as it was flown. Runs with the same vehicle share them. */
export function useFlownVehicle(vehicle: VehicleSpec | null): { mesh: VehicleMesh | null; analysis: Analysis | null; error: Error | null } {
  const key = useMemo(() => vehicle && JSON.stringify(vehicle.stages), [vehicle]);
  const mesh = useQuery(key && `fly:mesh:${key}`, () => loadMesh(vehicle!));
  const analysis = useQuery(key && `fly:analysis:${key}`, () => api.vehicles.analyze(vehicle!));
  return { mesh: mesh.data, analysis: analysis.data, error: mesh.error ?? analysis.error };
}

export function useFlown(ref: FlightRef | null): { flown: Flown | null; info: RunInfo | null; error: Error | null } {
  const { info, detail, error } = useRun(ref?.run ?? null);
  // A run that failed right at the start has nothing to load.
  const over = info !== null && !isActive(info) && !(info.status === "failed" && Object.keys(info.summary).length === 0);
  const flight = useFlight(over ? ref!.run : null, ref?.n ?? 0);
  // The configuration of a run never changes, while its details are fetched again with every change of its state.
  const mission = useMemo(() => missionOf(detail?.config), [detail === null]);
  const flown = useMemo(() => (flight.data && mission ? { flight: flight.data, vehicle: mission.vehicle, mission } : null), [flight.data, mission]);
  return { flown, info, error: error ?? flight.error };
}

/** A flight next to the one on screen. */
export interface Compared extends Drawn {
  ref: FlightRef;
  flown: Flown;
}

/** The flight on screen has the first colour. */
export const MAIN_COLOR = SERIES[0];
const OTHER_COLORS = SERIES.slice(1);
export const MOST_OTHERS = MOST_COMPARED - 1;

export const otherColors = (slots: Slots): Map<string, string> => slotColors(slots, OTHER_COLORS);

function useSlot(slots: Slots, index: number): Compared[] {
  const id = slots[index] || null;
  const ref = useMemo(() => (id ? parseRef(id) : null), [id]);
  const { flown, info } = useFlown(ref);
  const name = ref && info && refName(info, ref.n);
  const color = OTHER_COLORS[index]!;
  return useMemo(() => (id && ref && flown && name ? [{ id, ref, name, flight: flown.flight, flown, color }] : []), [id, ref, flown, name, color]);
}

/** Which flights are laid over the one on screen. The address keeps them. */
export function useOverlay(): { slots: Slots; lay: (id: string, on: boolean) => void } {
  const [picked, pick] = useQueryParam<string>("with", "");
  const slots = useMemo(() => parseSlots(picked), [picked]);
  const lay = (id: string, on: boolean) => {
    const ids = new Set(slots.filter(Boolean));
    if (on) ids.add(id);
    else ids.delete(id);
    const next = ids.size <= MOST_OTHERS ? assignSlots(slots, ids) : null;
    if (next) pick(formatSlots(next));
    else toast.info(`Up to ${MOST_OTHERS} flights can be laid over another one`);
  };
  return { slots, lay };
}

/** Flights picked for comparison, as far as they are loaded. Hooks have to be called equally often, hence one call per slot. */
export function useCompared(slots: Slots): Compared[] {
  const found = [useSlot(slots, 0), useSlot(slots, 1), useSlot(slots, 2), useSlot(slots, 3), useSlot(slots, 4)];
  return useMemo(() => found.flat(), found);
}

// --- batches ------------------------------------------------------------------------------------------

/** ms between looks at the results of a batch that is being flown. */
const PACE = 1500;

/** Results of a batch, which appear while it is flown. */
export function useBatch(info: RunInfo): Query<FlightBatch> {
  const key = `batch:${info.id}`;
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const news = `${info.status} ${info.progress}`;
  const seen = useRef(news);
  useEffect(() => {
    if (seen.current === news) return;
    seen.current = news;
    timer.current ??= setTimeout(() => {
      timer.current = undefined;
      invalidate(key);
    }, isActive(info) ? PACE : 0);
  }, [news, key]);
  useEffect(() => () => clearTimeout(timer.current), []);
  return useLasting(useQuery(key, () => api.runs.flights(info.id)), info.id);
}

/** Channels of the saved flights of a batch on a common clock. */
export function useEnsemble(run: string, channels: string[], saved: number, end?: number): Query<Container<{ flights: number[] }>> {
  return useLasting(useQuery(saved > 0 ? `ensemble:${run}:${channels.join()}:${end ?? ""}:${saved}` : null, () => api.runs.ensemble(run, channels, end)), run);
}

/** Every channel as a table, one row per sample. */
export function flightCsv(flight: Flight, names: Record<string, { components: string[]; unit: string }>): string {
  const columns = flight.channels.flatMap((name) => {
    const { size } = flight.channel(name)!;
    const { components = [], unit = "" } = names[name] ?? {};
    return Array.from({ length: size }, (_, i) => ({ head: `${name}${size > 1 ? `_${components[i] ?? i}` : ""}${unit ? ` (${unit})` : ""}`, values: flight.component(name, i)! }));
  });
  const lines = [["time (s)", ...columns.map((c) => c.head)].join(",")];
  for (let i = 0; i < flight.time.length; i++) lines.push([Number(flight.time[i]!.toFixed(6)), ...columns.map((c) => (Number.isFinite(c.values[i]!) ? Number(c.values[i]!.toPrecision(7)) : ""))].join(","));
  return `${lines.join("\n")}\n`;
}
