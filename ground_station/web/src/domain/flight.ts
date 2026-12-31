import { useCallback, useRef, useSyncExternalStore } from "react";
import type { Container } from "@studio/api/emb1";
import { equal } from "@studio/lib/equal";
import { locate } from "@studio/lib/sample";
import type { Playback } from "@studio/playback";
import type { FlightHeader } from "../api/client";
import type { Columns } from "../live/table";

/** A recorded flight as time columns, for FlightChart and RocketView: `flightColumns(await api.flights.data(id))`. */
export function flightColumns({ arrays }: Pick<Container<FlightHeader>, "arrays">): Columns {
  return { length: arrays.t?.length ?? 0, column: (name) => arrays[name] ?? null };
}

/** Something about the row of a flight at the time of its playback: `useFlightRow(flight, playback, (at) => at("altitude"))`. A column that is not there is NaN. */
export function useFlightRow<T>(flight: Columns, playback: Playback, select: (at: (column: string) => number) => T): T {
  const kept = useRef<{ value: T } | null>(null);
  const subscribe = useCallback((notify: () => void) => playback.onTime(notify), [playback]);
  return useSyncExternalStore(subscribe, () => {
    const { index, fraction } = locate(flight.column("t") ?? [], playback.time);
    const row = fraction > 0.5 ? index + 1 : index;
    const next = select((column) => flight.column(column)?.[row] ?? NaN);
    if (kept.current && equal(kept.current.value, next)) return kept.current.value;
    kept.current = { value: next };
    return next;
  });
}
