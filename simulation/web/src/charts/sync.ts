import { useState } from "react";
import { createStore, useStore, type StoreApi } from "zustand";

interface SyncState {
  /** x under the pointer, in any chart of the group. */
  hover: number | null;
  /** Visible x range; null shows everything. */
  range: [number, number] | null;
  /** The chart the pointer is in, which already shows its own cursor. */
  source: unknown;
}

/** Links the cursor and the zoom of charts that share an x axis. */
export class ChartSync {
  readonly store: StoreApi<SyncState> = createStore(() => ({ hover: null, range: null, source: null }));

  setHover(hover: number | null, source: unknown): void {
    if (hover !== this.store.getState().hover) this.store.setState({ hover, source });
  }

  setRange(range: [number, number] | null): void {
    this.store.setState({ range });
  }
}

/** One per group of charts; pass it to each as `sync`. */
export function useChartSync(): ChartSync {
  return useState(() => new ChartSync())[0];
}

/** x under the pointer in any chart of the group, or null. */
export const useHover = (sync: ChartSync): number | null => useStore(sync.store, (s) => s.hover);
