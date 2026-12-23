import { useEffect, useState } from "react";
import { create } from "zustand";
import { ApiError, api, errorMessage, isAbort } from "../api/client";
import type { Container } from "../api/emb1";
import type { VehicleSpec } from "../api/specs";
import type { Analysis, FieldError, MeshComponent } from "../api/types";
import { equal } from "../lib/equal";
import { refreshVehicles } from "./catalog";
import { useQuery } from "./query";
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
  analysing: boolean;
  /** Why there is no fresh analysis, when the reason is not a field. */
  analysisError: string | null;
  past: VehicleSpec[];
  future: VehicleSpec[];
}

const CLOSED: VehicleState = {
  id: null, draft: null, saved: null, dirty: false, loading: false, loadError: null,
  errors: [], analysis: null, analysing: false, analysisError: null, past: [], future: [],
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

let analysisTimer: ReturnType<typeof setTimeout> | undefined;
let analysisRequest: AbortController | undefined;

function scheduleAnalysis(delay = ANALYSIS_DELAY): void {
  clearTimeout(analysisTimer);
  analysisRequest?.abort();
  set({ analysing: true });
  analysisTimer = setTimeout(() => void analyse(), delay);
}

async function analyse(): Promise<void> {
  const { draft } = get();
  if (!draft) return;
  const request = (analysisRequest = new AbortController());
  try {
    const analysis = await api.vehicles.analyze(draft, request.signal);
    if (request === analysisRequest) set({ analysis, errors: [], analysisError: null, analysing: false });
  } catch (error) {
    if (isAbort(error) || request !== analysisRequest) return;
    const errors = error instanceof ApiError ? error.errors : [];
    set({ errors, analysisError: errors.length ? null : errorMessage(error), analysing: false });
  }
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
    clearTimeout(analysisTimer);
    analysisRequest?.abort();
    set(CLOSED);
    useSettings.getState().set({ vehicleId: null });
  },
};

// --- mesh ---------------------------------------------------------------------------------

/** Triangles of every component in body axes: metres, origin at the tail, +z to the nose. */
export interface VehicleMesh {
  components: (MeshComponent & { vertices: Float32Array; faces: Uint32Array })[];
}

function toVehicleMesh({ header, arrays }: Container<{ components: MeshComponent[] }>): VehicleMesh {
  return {
    components: header.components.map((component, i) => ({
      ...component,
      vertices: Float32Array.from(arrays[`v${i}`] ?? []),
      faces: Uint32Array.from(arrays[`f${i}`] ?? []),
    })),
  };
}

const identities = new WeakMap<object, number>();
let identityCount = 0;

/** A number per object, so that immutable documents can serve as cache keys. */
function identity(object: object): number {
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
  useEffect(() => {
    // Nothing but the stages has a shape; other edits reuse the cached mesh.
    if (draft?.stages === settled.draft?.stages) return;
    const editing = settled.draft !== null && settled.id === id;
    const timer = setTimeout(() => setSettled({ id, draft }), editing ? ANALYSIS_DELAY : 0);
    return () => clearTimeout(timer);
  }, [id, draft, settled]);

  const key = settled.draft && `mesh:${identity(settled.draft.stages)}`;
  const { data, error, loading } = useQuery(key, async () => toVehicleMesh(await api.vehicles.mesh(settled.draft!)));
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
