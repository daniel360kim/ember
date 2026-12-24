import { useEffect, useState } from "react";
import { createStore, useStore, type StoreApi } from "zustand";
import { useLatest } from "../lib/dom";

interface PlaybackState {
  /** Current time, s. Charts draw it as a line, 3D scenes show this moment. */
  time: number;
  start: number;
  end: number;
  playing: boolean;
  /** Seconds of flight per second of wall time; "auto" follows `pace`. */
  speed: number | "auto";
  /** The speed that suits each moment, if the page offers one: slow while much happens. */
  pace: ((time: number) => number) | null;
  loop: boolean;
}

/** One clock shared by the 3D view, the charts and the transport bar of a page. */
export class Playback {
  readonly store: StoreApi<PlaybackState>;
  private frame = 0;
  private last = 0;

  constructor(start = 0, end = 0) {
    this.store = createStore(() => ({ time: start, start, end, playing: false, speed: 1, pace: null, loop: false }));
  }

  get time(): number {
    return this.store.getState().time;
  }

  get playing(): boolean {
    return this.store.getState().playing;
  }

  /** Calls back on every change of the time. */
  onTime(listener: (time: number) => void): () => void {
    return this.store.subscribe((state, before) => {
      if (state.time !== before.time) listener(state.time);
    });
  }

  setRange(start: number, end: number): void {
    this.store.setState((s) => ({ start, end, time: Math.min(Math.max(s.time, start), end) }));
  }

  seek(time: number): void {
    this.store.setState((s) => ({ time: Math.min(Math.max(time, s.start), s.end) }));
  }

  setSpeed(speed: number | "auto"): void {
    this.store.setState({ speed });
  }

  /** Offers a speed that changes on the way. It is used until somebody chooses another one. */
  setPace(pace: ((time: number) => number) | null): void {
    this.store.setState((s) => ({ pace, speed: pace && !s.pace ? "auto" : !pace && s.speed === "auto" ? 1 : s.speed }));
  }

  setLoop(loop: boolean): void {
    this.store.setState({ loop });
  }

  play(): void {
    const { playing, time, start, end } = this.store.getState();
    if (playing || end <= start) return;
    this.store.setState({ playing: true, time: time >= end ? start : time });
    this.last = performance.now();
    this.frame = requestAnimationFrame(this.advance);
  }

  pause(): void {
    cancelAnimationFrame(this.frame);
    this.store.setState({ playing: false });
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  private readonly advance = (now: number): void => {
    // A long pause between frames means the tab was hidden; do not jump over it. A frame may also have begun before `play` was called.
    const elapsed = Math.min(Math.max(now - this.last, 0) / 1000, 0.1);
    this.last = now;
    const { time, start, end, loop } = this.store.getState();
    const next = time + elapsed * speedOf(this.store.getState());
    if (next < end) this.store.setState({ time: next });
    else if (loop) this.store.setState({ time: start });
    else {
      this.store.setState({ time: end, playing: false });
      return;
    }
    this.frame = requestAnimationFrame(this.advance);
  };
}

/** The speed at this moment. */
export const speedOf = ({ speed, pace, time }: PlaybackState): number => (speed === "auto" ? (pace?.(time) ?? 1) : speed);

/** A playback clock that lives as long as the component and covers [start, end]. */
export function usePlayback(start: number, end: number): Playback {
  const [playback] = useState(() => new Playback(start, end));
  useEffect(() => playback.setRange(start, end), [playback, start, end]);
  useEffect(() => () => playback.pause(), [playback]);
  return playback;
}

/** A position on the x axis that charts show as a line and move on a click. To them it is a playback that stands still. */
export function useCursor(value: number, end: number, onMove: (x: number) => void): Playback {
  const cursor = usePlayback(0, Math.max(end, value));
  const latest = useLatest({ value, onMove });
  useEffect(() => cursor.seek(value), [cursor, value, end]);
  useEffect(() => cursor.onTime((x) => Math.abs(x - latest.current.value) > 1e-9 && latest.current.onMove(x)), [cursor, latest]);
  return cursor;
}

export function usePlaybackState<T>(playback: Playback, select: (state: PlaybackState) => T): T {
  return useStore(playback.store, select);
}
