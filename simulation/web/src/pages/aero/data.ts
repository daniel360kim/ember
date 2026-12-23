import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import type { VehicleSpec } from "../../api/specs";
import type { AeroResult, AeroRun, RunInfo } from "../../api/types";
import { setIn } from "../../lib/path";
import { invalidate, useQuery, type Query } from "../../state/query";
import { useRuns } from "../../state/runs";
import { identity } from "../../state/vehicle";
import { toFlow, type Flow } from "./flow";

/** Server data of this page. */

const RUNS = "aero:runs";
/** ms between looks at the results of runs that are at work. */
const PACE = 700;

/** An aero run: its state, which is live, and what it has found. */
export interface FlowRun {
  info: RunInfo;
  /** Null until it has been asked for. */
  found: AeroRun | null;
}

export interface FlowRuns {
  /** Newest first. */
  runs: FlowRun[];
  loading: boolean;
  /** Why there is nothing to show. */
  error: string | null;
  reload: () => void;
}

/** Every aero run. Results follow while solvers work. */
export function useFlowRuns(): FlowRuns {
  const infos = useRuns("aero");
  const { data, error, reload } = useQuery(RUNS, api.aero.runs);
  const news = infos.map((r) => `${r.id} ${r.status} ${r.progress.toFixed(3)}`).join();
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => {
    timer.current ??= setTimeout(() => {
      timer.current = undefined;
      invalidate(RUNS);
    }, PACE);
  }, [news]);
  useEffect(
    () => () => {
      clearTimeout(timer.current);
      timer.current = undefined;
    },
    [],
  );
  const runs = useMemo(() => infos.map((info) => ({ info, found: data?.find((r) => r.id === info.id) ?? null })), [infos, data]);
  return { runs, loading: !data && !error, error: data ? null : (error?.message ?? null), reload };
}

export { refreshDatabases, useDatabases } from "../../state/catalog";

/** Solution `n` of a run. The one before stays while the next is on its way, so the answer says which it is. */
export function useFlow(run: string, n: number | null): Query<{ n: number; flow: Flow }> {
  return useLasting(useQuery(n === null ? null : `flow:${run}/${n}`, async () => ({ n: n!, flow: toFlow(await api.runs.flow(run, n!)) })), run);
}

/** Keeps showing the last data of the same `owner` while other data are loading. */
export function useLasting<T, Q extends Query<T>>(query: Q & Query<T>, owner: string): Q {
  const [last, setLast] = useState<{ owner: string; data: T } | null>(null);
  if (query.data && (query.data !== last?.data || owner !== last.owner)) setLast({ owner, data: query.data });
  return { ...query, data: query.data ?? (last?.owner === owner ? last.data : null) };
}

/** A value once it has stopped changing for a moment. */
export function useSettled<T>(value: T, delay = 160): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return settled;
}

const plain = new WeakMap<VehicleSpec, VehicleSpec>();

/** The vehicle flying with the built-in aerodynamic model alone. */
export function withoutDatabase(spec: VehicleSpec): VehicleSpec {
  if (!spec.aero.database) return spec;
  let copy = plain.get(spec);
  if (!copy) plain.set(spec, (copy = setIn(spec, ["aero", "database"], null)));
  return copy;
}

export interface SweepRequest {
  spec: VehicleSpec;
  machs: readonly number[];
  alphasDeg: readonly number[];
  altitude: number;
  powerOn?: boolean;
}

/** Coefficients on a grid of conditions. Pass null while there is nothing to ask for. */
export function useCoefficients(request: SweepRequest | null): Query<AeroResult> & { reload: () => void } {
  const key = request && `coefficients:${identity(request.spec)}:${request.machs.join()}:${request.alphasDeg.join()}:${request.altitude}:${request.powerOn ?? false}`;
  return useQuery(key, () => {
    const { spec, machs, alphasDeg, altitude, powerOn = false } = request!;
    return api.vehicles.aero({ spec, machs: [...machs], alphas_deg: [...alphasDeg], altitude, power_on: powerOn });
  });
}
