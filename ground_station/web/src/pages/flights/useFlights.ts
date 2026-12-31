import { useCallback, useEffect, useRef, useState } from "react";
import type { Container } from "@studio/api/emb1";
import { api, errorMessage, type FlightHeader } from "@/api/client";
import type { FlightInfo } from "@/api/types";
import { useEvents } from "@/live";
import { useLiveStore } from "@/live/store";

export interface FlightList {
  /** Newest first, null before the first answer. */
  flights: FlightInfo[] | null;
  /** Why the list could not be read. What was read before is still there. */
  error: string | null;
  reload: () => Promise<FlightInfo[] | null>;
}

/** The flights on this computer. They are read again when a recording has ended or a log has arrived. */
export function useFlights(): FlightList {
  const [flights, setFlights] = useState<FlightInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const asked = useRef(0);
  const reload = useCallback(async () => {
    const mine = ++asked.current;
    try {
      const list = await api.flights.list();
      if (mine === asked.current) {
        setFlights(list);
        setError(null);
      }
      return list;
    } catch (e) {
      if (mine === asked.current) setError(errorMessage(e));
      return null;
    }
  }, []);
  // The station writes an event when a file is closed, thrown away or has arrived: after it is done, unlike the state.
  const news = useEvents().findLast((e) => e.kind === "app" || e.kind === "link")?.n;
  const server = useLiveStore((s) => s.server);
  useEffect(() => void reload(), [reload, news, server]);
  return { flights, error, reload };
}

/** More rows than a flight has at 1000 a second, so that nothing is thinned out: the charts do that for the part in sight. */
const ROWS = 200_000;

export interface FlightData {
  data: Container<FlightHeader> | null;
  error: string | null;
}

const NOTHING: FlightData = { data: null, error: null };

/** The rows of a flight. Null for `id` loads nothing. */
export function useFlightData(id: string | null, attempt = 0): FlightData {
  const [loaded, setLoaded] = useState<FlightData & { of: string | null }>({ ...NOTHING, of: null });
  useEffect(() => {
    if (id === null) return;
    const left = new AbortController();
    setLoaded({ ...NOTHING, of: id });
    api.flights.data(id, ROWS, left.signal).then(
      (data) => setLoaded({ data, error: null, of: id }),
      (error: unknown) => left.signal.aborted || setLoaded({ data: null, error: errorMessage(error), of: id }),
    );
    return () => left.abort();
  }, [id, attempt]);
  return loaded.of === id ? loaded : NOTHING;
}
