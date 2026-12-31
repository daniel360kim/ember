import { useState } from "react";
import { createStore, useStore, type StoreApi } from "zustand";
import { ChartSync } from "@studio/charts/sync";

interface ViewState {
  /** Seconds in sight, or null for everything. */
  window: number | null;
  /** Session time at which the picture was held, or null while it follows. */
  held: number | null;
}

export const WINDOWS: readonly { value: number; label: string }[] = [
  { value: 10, label: "10 s" }, { value: 30, label: "30 s" }, { value: 60, label: "1 min" }, { value: 300, label: "5 min" }, { value: 0, label: "All" },
];

/** What the live charts of a page show together: how much time, whether they follow, the zoom and the pointer. */
export class ChartView {
  readonly sync = new ChartSync();
  readonly store: StoreApi<ViewState>;

  constructor(window: number | null) {
    this.store = createStore(() => ({ window, held: null }));
  }

  setWindow(window: number | null): void {
    this.sync.setRange(null);
    this.store.setState({ window });
  }

  /** Keeps the picture as it is. Rows keep arriving and are there when it follows again. */
  hold(at: number): void {
    this.store.setState({ held: at });
  }

  follow(): void {
    this.sync.setRange(null);
    this.store.setState({ held: null });
  }
}

/** One for the live charts of a page; pass it to each of them and to `ChartControls`. */
export const useChartView = (window: number | null = 30): ChartView => useState(() => new ChartView(window))[0];

/** The times in sight. A zoom comes first. */
export function rangeOf({ window, held }: ViewState, zoom: readonly [number, number] | null, first: number, newest: number): [number, number] {
  if (zoom) return [zoom[0], zoom[1]];
  const end = held ?? newest;
  if (window === null) return [Math.min(first, end - 1), end];
  // Until there is as much as the window shows, the line grows to the right.
  const start = Math.max(first, end - window);
  return [start, start + window];
}

export const useViewState = (view: ChartView): ViewState => useStore(view.store);
export const useZoom = (view: ChartView): [number, number] | null => useStore(view.sync.store, (s) => s.range);
