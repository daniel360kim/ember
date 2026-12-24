import { useMemo, useState } from "react";
import { api } from "../../../api/client";
import type { Schemas } from "../../../api/types";
import { equal } from "../../../lib/equal";
import { useParameters } from "../../../state/catalog";
import { useQuery } from "../../../state/query";
import { isActive, useRun, useRunsStore } from "../../../state/runs";
import { toast } from "../../../ui";
import { missionOf } from "../../fly/data";
import { withFlights } from "../../fly/setup/mission";
import type { Board } from "../board";
import { useFirmware } from "../data";
import { usePage } from "../page";
import { missionFor, useUsual } from "../rehearsal/conditions";
import { releasesOf, summaryOf, type Summary } from "./releases";

/** The many flights of a board: how they are started, and what has come of the last ones. */

/** The batch that this board has flown last, if it is still there. `outdated`: with an earlier policy, or other gains. */
export function useLastBatch({ origin, id }: Board): { run: string | null; outdated: boolean } {
  const kept = usePage((s) => s.batches[origin]);
  const there = useRunsStore((s) => kept !== undefined && (!s.loaded || s.runs.some((r) => r.id === kept.run)));
  return { run: there ? kept!.run : null, outdated: there && kept!.board !== id };
}

/** Starts many flights that differ as much as real ones do. `obstacle`: why it cannot. */
export function useStartBatch(board: Board, schemas: Schemas) {
  const [busy, setBusy] = useState(false);
  const usual = useUsual(board, schemas);
  const flights = usePage((s) => s.flights);
  const { data: parameters } = useParameters();
  const { data: firmware } = useFirmware();
  const { info } = useRun(useLastBatch(board).run);
  const start = async () => {
    setBusy(true);
    const { vehicle, ...settings } = missionFor(board, usual.mission) as typeof usual.mission;
    const config = { ...withFlights({ ...settings, name: `${vehicle.name}, ${flights} flights with ${board.name} on board` }, flights, vehicle, parameters ?? []), vehicle };
    try {
      const run = await api.runs.create("flight", config);
      usePage.setState((s) => ({ batches: { ...s.batches, [board.origin]: { run: run.id, board: board.id } } }));
    } catch (error) {
      toast.error("The flights could not be started", error, config);
    }
    setBusy(false);
  };
  return { flights, busy: busy || (info !== null && isActive(info)), obstacle: firmware?.problem ?? null, ready: parameters !== null, start: () => void start() };
}

/** Why an outdated batch says nothing about the board as it is. */
export const whatChanged = ({ policy }: Board): string => (policy ? "The training has gone on" : "The gains have changed");

/** What the last batch comes to once it is over, for a rocket that has not changed since. */
export function useBatchSummary(board: Board): { summary: Summary | Error | null; flying: boolean } {
  const { run, outdated } = useLastBatch(board);
  const { info, detail } = useRun(run);
  const flying = info !== null && isActive(info);
  const { data } = useQuery(info && !flying ? `batch-results:${info.id}` : null, () => api.runs.flights(info!.id));
  const flown = useMemo(() => missionOf(detail?.config)?.vehicle, [run, detail === null]);
  const summary = useMemo(() => (data && data.flights.length > 0 ? summaryOf(releasesOf(data.flights, data.saved)) : null), [data]);
  if (!summary || !flown) return { summary: null, flying };
  const changed = outdated ? whatChanged(board) : equal(flown, board.rocket.spec) ? null : "The design has changed";
  return { summary: changed === null ? summary : new Error(`${changed} since the last flights`), flying };
}
