import { useMemo } from "react";
import { api } from "../../api/client";
import type { Container } from "../../api/emb1";
import type { MissionSpec, VehicleSpec } from "../../api/specs";
import type { FlightBatch, RunInfo } from "../../api/types";
import { OTHER_COLORS } from "../../domain/overlay";
import type { Slots } from "../../domain/slots";
import { fetchChannels } from "../../state/catalog";
import { fetchFlight, useFlight, type Flight } from "../../state/flights";
import { fetchQuery, useLasting, useQuery, type Query } from "../../state/query";
import { hasEnded, isActive, useGrowing, useRun } from "../../state/runs";
import { fetchRunVehicle } from "../../state/vehicle";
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

/** ms; a flight that takes longer is waited for where its progress can be seen. Going there costs a computer without a graphics card a second or two. */
const SHORT = 4000;

/**
 * Waits for a flight that has just been started and loads what its replay needs. Most are computed in less time than it takes
 * to look at a picture of the pad meanwhile, so nothing is shown in between. What goes wrong here is reported by the replay.
 * `left`: comes when nobody looks any more.
 */
export async function untilFlown(run: string, left: AbortSignal): Promise<void> {
  const details = () => fetchQuery(`run:${run}`, () => api.runs.get(run));
  const early = Promise.allSettled([fetchChannels(), details().then(({ config }) => fetchRunVehicle(missionOf(config)!.vehicle))]);
  if (await hasEnded(run, SHORT, left)) await Promise.allSettled([early, details(), fetchFlight(run)]);
}

/** A flight next to the one on screen. */
export interface Compared extends Drawn {
  ref: FlightRef;
  flown: Flown;
}

function useSlot(slots: Slots, index: number): Compared[] {
  const id = slots[index] || null;
  const ref = useMemo(() => (id ? parseRef(id) : null), [id]);
  const { flown, info } = useFlown(ref);
  const name = ref && info && refName(info, ref.n);
  const color = OTHER_COLORS[index]!;
  return useMemo(() => (id && ref && flown && name ? [{ id, ref, name, flight: flown.flight, flown, color }] : []), [id, ref, flown, name, color]);
}

/** Flights picked for comparison, as far as they are loaded. Hooks have to be called equally often, hence one call per slot. */
export function useCompared(slots: Slots): Compared[] {
  const found = [useSlot(slots, 0), useSlot(slots, 1), useSlot(slots, 2), useSlot(slots, 3), useSlot(slots, 4)];
  return useMemo(() => found.flat(), found);
}

// --- batches ------------------------------------------------------------------------------------------

/** Results of a batch, which appear while it is flown. */
export const useBatch = (info: RunInfo): Query<FlightBatch> => useGrowing(`batch:${info.id}`, info, () => api.runs.flights(info.id));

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
