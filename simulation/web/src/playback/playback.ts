import { useEffect, useState } from "react";
import { createStore, useStore, type StoreApi } from "zustand";

interface PlaybackState {
  /** Current time, s. Charts draw it as a line, 3D scenes show this moment. */
  time: number;
  start: number;
  end: number;
  playing: boolean;
  /** Seconds of flight per second of wall time. */
  speed: number;
  loop: boolean;
}

/** One clock shared by the 3D view, the charts and the transport bar of a page. */
export class Playback {
  readonly store: StoreApi<PlaybackState>;
  private frame = 0;
  private last = 0;

  constructor(start = 0, end = 0) {
    this.store = createStore(() => ({ time: start, start, end, playing: false, speed: 1, loop: false }));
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

  setSpeed(speed: number): void {
    this.store.setState({ speed });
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
    // A long pause between frames means the tab was hidden; do not jump over it.
    const elapsed = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    const { time, start, end, speed, loop } = this.store.getState();
    const next = time + elapsed * speed;
    if (next < end) this.store.setState({ time: next });
    else if (loop) this.store.setState({ time: start });
    else {
      this.store.setState({ time: end, playing: false });
      return;
    }
    this.frame = requestAnimationFrame(this.advance);
  };
}

/** A playback clock that lives as long as the component and covers [start, end]. */
export function usePlayback(start: number, end: number): Playback {
  const [playback] = useState(() => new Playback(start, end));
  useEffect(() => playback.setRange(start, end), [playback, start, end]);
  useEffect(() => () => playback.pause(), [playback]);
  return playback;
}

export function usePlaybackState<T>(playback: Playback, select: (state: PlaybackState) => T): T {
  return useStore(playback.store, select);
}
