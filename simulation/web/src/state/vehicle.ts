import { useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { ApiError, api, errorMessage } from "../api/client";
import type { Container } from "../api/emb1";
import type { VehicleSpec } from "../api/specs";
import type { Analysis, FieldError, MeshComponent } from "../api/types";
import { equal } from "../lib/equal";
import { refreshVehicles } from "./catalog";
import { fetchQuery, useQuery } from "./query";
import { useSettings } from "./settings";

/**
 * The vehicle every page works on. Pages edit `draft`; the file on disk changes only when
 * the draft is saved. Every edit triggers an analysis, which also validates.
 */
export interface VehicleState {
  /** File stem in the workspace; null for a vehicle that was never saved. */
  id: string | null;
  draft: VehicleSpec | null;
  saved: VehicleSpec | null;
  dirty: boolean;
  loading: boolean;
  /** Why the vehicle could not be opened. */
  loadError: string | null;
  /** Validation failures of the draft, by path. */
  errors: FieldError[];
  /** Of the last valid draft. */
  analysis: Analysis | null;
  /** The draft that `analysis` is about. */
  analysed: VehicleSpec | null;
  analysing: boolean;
  /** Why there is no fresh analysis, when the reason is not a field. */
  analysisError: string | null;
  past: VehicleSpec[];
  future: VehicleSpec[];
}

const CLOSED: VehicleState = {
  id: null, draft: null, saved: null, dirty: false, loading: false, loadError: null,
  errors: [], analysis: null, analysed: null, analysing: false, analysisError: null, past: [], future: [],
};

export const useVehicle = create<VehicleState>(() => CLOSED);

const { getState: get, setState: set } = useVehicle;

const UNDO_LIMIT = 200;
/** Edits of one field that follow each other this quickly (ms) are undone together. */
const SAME_EDIT = 800;
const ANALYSIS_DELAY = 180;

let lastEdit = { group: "", time: 0 };

function changeDraft(draft: VehicleSpec, history: Pick<VehicleState, "past" | "future">): void {
  set((s) => ({ draft, dirty: s.saved === null || !equal(draft, s.saved), ...history }));
  scheduleAnalysis();
}

/** Runs while the user may still be typing. */
let analysisTimer: ReturnType<typeof setTimeout> | undefined;
/** The analysis under way. */
let analysisRequest: AbortController | undefined;

function scheduleAnalysis(delay = ANALYSIS_DELAY): void {
  clearTimeout(analysisTimer);
  set({ analysing: true });
  analysisTimer = setTimeout(() => {
    analysisTimer = undefined;
    void analyse();
  }, delay);
}

/** Before another document takes the place of the draft. */
function dropAnalysis(): void {
  clearTimeout(analysisTimer);
  analysisTimer = undefined;
  analysisRequest?.abort();
  analysisRequest = undefined;
}

/**
 * One at a time: the server finishes what it has begun even if nobody waits for it any more,
 * and a CAD model keeps it busy for a while. Edits made meanwhile are analysed together.
 */
async function analyse(): Promise<void> {
  const { draft } = get();
  if (!draft || analysisRequest) return;
  const request = (analysisRequest = new AbortController());
  let outcome: Partial<VehicleState>;
  try {
    outcome = { analysis: await api.vehicles.analyze(draft, request.signal), analysed: draft, errors: [], analysisError: null };
  } catch (error) {
    const errors = error instanceof ApiError ? error.errors : [];
    outcome = { errors, analysisError: errors.length ? null : errorMessage(error) };
  }
  if (request !== analysisRequest) return;
  analysisRequest = undefined;
  if (get().draft === draft) {
    set({ ...outcome, analysing: false });
    return;
  }
  // What was wrong with an earlier draft no longer matters, while its numbers are nearer than older ones.
  if (outcome.analysis) set(outcome);
  if (analysisTimer === undefined) void analyse();
}

let opening = "";

/** Actions on the current vehicle. */
export const vehicle = {
  /** Loads a saved vehicle and makes it the current one. Unsaved edits are dropped; ask first. */
  async open(id: string): Promise<void> {
    opening = id;
    set({ loading: true, loadError: null });
    try {
      const { spec } = await api.vehicles.get(id);
      if (opening !== id) return;
      lastEdit = { group: "", time: 0 };
      dropAnalysis();
      set({ ...CLOSED, id, draft: spec, saved: spec });
      useSettings.getState().set({ vehicleId: id });
      scheduleAnalysis(0);
    } catch (error) {
      if (opening === id) set({ loading: false, loadError: errorMessage(error) });
    }
  },

  /** Starts from a document that is not in the workspace yet, for example an import. */
  start(spec: VehicleSpec): void {
    opening = "";
    dropAnalysis();
    set({ ...CLOSED, draft: spec, dirty: true });
    scheduleAnalysis(0);
  },

  /** Replaces the draft. Quick successive edits with the same `group` undo as one step. */
  edit(next: VehicleSpec, group = ""): void {
    const { draft, past } = get();
    if (!draft || next === draft) return;
    const time = Date.now();
    const continues = group !== "" && group === lastEdit.group && time - lastEdit.time < SAME_EDIT;
    lastEdit = { group, time };
    changeDraft(next, { past: continues ? past : [...past, draft].slice(-UNDO_LIMIT), future: [] });
  },

  undo(): void {
    const { draft, past, future } = get();
    const previous = past.at(-1);
    if (!draft || !previous) return;
    lastEdit.group = "";
    changeDraft(previous, { past: past.slice(0, -1), future: [draft, ...future] });
  },

  redo(): void {
    const { draft, past, future } = get();
    const next = future[0];
    if (!draft || !next) return;
    lastEdit.group = "";
    changeDraft(next, { past: [...past, draft], future: future.slice(1) });
  },

  /** Back to the file on disk, as an edit that can be undone. */
  revert(): void {
    const { saved } = get();
    if (saved) vehicle.edit(saved);
  },

  /** Writes the draft to the workspace. Validation failures end up in `errors` and are thrown. */
  async save(): Promise<void> {
    const { id, draft } = get();
    if (!draft) return;
    try {
      const document = id === null ? await api.vehicles.create(draft) : await api.vehicles.save(id, draft);
      set((s) => {
        // The server fills in blank names. Keep our object when nothing changed, so that undo still finds the saved state.
        const saved = equal(document.spec, draft) ? draft : document.spec;
        const current = s.draft === draft ? saved : s.draft;
        return { id: document.id, saved, draft: current, dirty: current !== saved };
      });
      useSettings.getState().set({ vehicleId: document.id });
      refreshVehicles();
    } catch (error) {
      if (error instanceof ApiError && error.errors.length) set({ errors: error.errors });
      throw error;
    }
  },

  close(): void {
    opening = "";
    dropAnalysis();
    set(CLOSED);
    useSettings.getState().set({ vehicleId: null });
  },
};

/** Analysis of the file on disk, to compare the draft with. Null while there is no difference. */
export function useSavedAnalysis(): Analysis | null {
  const saved = useVehicle((s) => (s.dirty ? s.saved : null));
  const { data } = useQuery(saved && `analysis:${identity(saved)}`, () => api.vehicles.analyze(saved!));
  return saved && data;
}

// --- mesh ---------------------------------------------------------------------------------

/** Triangles of every component in body axes: metres, origin at the tail, +z to the nose. */
export interface VehicleMesh {
  components: (MeshComponent & { vertices: Float32Array; faces: Uint32Array })[];
}

/** Display mesh of any vehicle, for a preview. The current one has `useVehicleMesh`. */
export const loadMesh = async (spec: VehicleSpec): Promise<VehicleMesh> => toVehicleMesh(await api.vehicles.mesh(spec));

function toVehicleMesh({ header, arrays }: Container<{ components: MeshComponent[] }>): VehicleMesh {
  return {
    components: header.components.map((component, i) => ({
      ...component,
      vertices: Float32Array.from(arrays[`v${i}`] ?? []),
      faces: Uint32Array.from(arrays[`f${i}`] ?? []),
    })),
  };
}

/** Shape and stations of a vehicle as a run was made with it. Runs with the same vehicle share them. */
export function useRunVehicle(vehicle: VehicleSpec | null): { mesh: VehicleMesh | null; analysis: Analysis | null; error: Error | null } {
  const key = useMemo(() => vehicle && shapeKey(vehicle), [vehicle]);
  const mesh = useQuery(key && `run-mesh:${key}`, () => loadMesh(vehicle!));
  const analysis = useQuery(key && `run-analysis:${key}`, () => api.vehicles.analyze(vehicle!));
  return { mesh: mesh.data, analysis: analysis.data, error: mesh.error ?? analysis.error };
}

/** The same outside a component, for a run that is about to be shown. */
export async function fetchRunVehicle(vehicle: VehicleSpec): Promise<void> {
  const key = shapeKey(vehicle);
  await Promise.all([fetchQuery(`run-mesh:${key}`, () => loadMesh(vehicle)), fetchQuery(`run-analysis:${key}`, () => api.vehicles.analyze(vehicle))]);
}

const shapeKey = (vehicle: VehicleSpec): string => JSON.stringify(vehicle.stages);

const identities = new WeakMap<object, number>();
let identityCount = 0;

/** A number per object, so that immutable documents can serve as cache keys. */
export function identity(object: object): number {
  let n = identities.get(object);
  if (n === undefined) identities.set(object, (n = ++identityCount));
  return n;
}

/**
 * Display mesh of the draft. It follows edits after a short pause and keeps showing the last
 * valid shape while a new one is computed or the draft is invalid.
 */
export function useVehicleMesh(): { mesh: VehicleMesh | null; loading: boolean; error: string | null } {
  const draft = useVehicle((s) => s.draft);
  const id = useVehicle((s) => s.id);
  const [settled, setSettled] = useState({ id, draft });
  const key = settled.draft && `mesh:${identity(settled.draft.stages)}`;
  const { data, error, loading } = useQuery(key, () => loadMesh(settled.draft!));
  useEffect(() => {
    // Nothing but the stages has a shape; other edits reuse the cached mesh.
    if (draft?.stages === settled.draft?.stages) return;
    const editing = settled.draft !== null && settled.id === id;
    if (editing && loading) return; // one at a time, like the analysis
    const timer = setTimeout(() => setSettled({ id, draft }), editing ? ANALYSIS_DELAY : 0);
    return () => clearTimeout(timer);
  }, [id, draft, settled, loading]);

  const upToDate = settled.draft?.stages === draft?.stages;
  // Right after another vehicle was opened, `data` is still the shape of the one before.
  const own = upToDate || settled.id === id ? data : null;
  const [last, setLast] = useState<{ id: string | null; mesh: VehicleMesh } | null>(null);
  if (own && (own !== last?.mesh || id !== last.id)) setLast({ id, mesh: own });
  const invalid = error instanceof ApiError && error.errors.length > 0;
  return {
    mesh: own ?? (last?.id === id ? last.mesh : null),
    loading: loading || !upToDate,
    error: error && !invalid ? error.message : null,
  };
}
