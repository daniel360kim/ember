import { useRef } from "react";
import { create } from "zustand";
import type { CadReport } from "../../api/types";
import type { VehicleSpec } from "../../api/specs";
import { api } from "../../api/client";
import { useQuery } from "../../state/query";
import { useVehicle } from "../../state/vehicle";

/** What the parts of the Design page share besides the vehicle itself. */
interface DesignState {
  dialog: null | { kind: "import"; file?: File } | { kind: "save-as" } | { kind: "motor"; path: string; tab?: MotorTab };
  /** X-ray as chosen by hand; null shows the inside only when something inside is selected. */
  xray: boolean | null;
  /** Nozzle deflection shown on the model, deg; null while the model just stands there. */
  deflection: readonly [number, number] | null;
  /** Counts requests to rename the selection, which put the cursor into the name field. */
  renames: number;
  /** The palette of components is open. */
  adding: boolean;
}

export type MotorTab = "library" | "online" | "grain";

export const useDesign = create<DesignState>(() => ({ dialog: null, xray: null, deflection: null, renames: 0, adding: false }));

export const openDialog = (dialog: DesignState["dialog"]): void => useDesign.setState({ dialog });
export const closeDialog = (): void => useDesign.setState({ dialog: null });
export const askForName = (): void => useDesign.setState((s) => ({ renames: s.renames + 1 }));

let expected = -Infinity;

/** Tells the server, once a minute at most, that somebody is about to import a file. The first CAD model is read a second sooner that way. */
export function expectImport(): void {
  if (performance.now() - expected < 60_000) return;
  expected = performance.now();
  void api.vehicles.expectImport().catch(() => undefined);
}

/** Parts by file, also those that were left out of a later reading. */
const found = new Map<string, readonly string[]>();

async function describe(spec: VehicleSpec, stage: number): Promise<CadReport | null> {
  const model = spec.stages[stage]!.cad;
  if (!model) return null;
  const report = await api.vehicles.cad(spec, stage);
  found.set(model.file, [...new Set([...(found.get(model.file) ?? []), ...report.parts.map((p) => p.name)])]);
  return report;
}

/**
 * How the CAD model of every stage was understood; null for stages without one. It follows the
 * analysis, after which the server remembers the model, and keeps the last answer until then.
 */
export function useCadReports(spec: VehicleSpec): readonly (CadReport | null)[] {
  const analysed = useVehicle((s) => s.analysed);
  const models = analysed?.stages.map((stage) => stage.cad) ?? [];
  const key = models.some(Boolean) ? `cad:${JSON.stringify(models)}` : null;
  const { data } = useQuery(key, () => Promise.all(models.map((_, stage) => describe(analysed!, stage))));
  const filesOf = (stages: VehicleSpec["stages"]) => JSON.stringify(stages.map((stage) => stage.cad?.file ?? null));
  const last = useRef<{ files: string; reports: readonly (CadReport | null)[] }>({ files: "", reports: [] });
  if (data && analysed) last.current = { files: filesOf(analysed.stages), reports: data };
  return last.current.files === filesOf(spec.stages) ? last.current.reports : [];
}

/** Names of the parts of every CAD stage, also of those that are left out. */
export const cadPartNames = (spec: VehicleSpec, reports: readonly (CadReport | null)[]): string[][] =>
  spec.stages.map((stage, i) => (stage.cad ? [...new Set([...(found.get(stage.cad.file) ?? []), ...(reports[i]?.parts.map((p) => p.name) ?? []), ...stage.cad.ignore_parts])] : []));
