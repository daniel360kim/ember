type Listener = () => void;

const hidden = (): boolean => typeof document !== "undefined" && document.visibilityState === "hidden";

/** Tells its listeners about changes, but not more often than `hz` times a second, and not at all while nobody can see the page. */
class Pace {
  private readonly listeners = new Set<Listener>();
  private readonly interval: number;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private last = -Infinity;
  private pending = false;

  constructor(hz: number) {
    this.interval = 1000 / hz;
  }

  readonly subscribe = (listener: Listener): (() => void) => {
    if (this.listeners.size === 0) document.addEventListener("visibilitychange", this.onVisible);
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
      if (this.listeners.size > 0) return;
      document.removeEventListener("visibilitychange", this.onVisible);
      clearTimeout(this.timer);
      this.timer = undefined;
      this.pending = false;
    };
  };

  changed(): void {
    if (this.listeners.size === 0 || this.timer !== undefined) return;
    if (hidden()) {
      this.pending = true;
      return;
    }
    const wait = this.last + this.interval - performance.now();
    if (wait <= 0) this.fire();
    else this.timer = setTimeout(this.fire, wait);
  }

  private readonly fire = (): void => {
    this.timer = undefined;
    this.pending = false;
    this.last = performance.now();
    for (const listener of [...this.listeners]) listener();
  };

  private readonly onVisible = (): void => {
    if (!hidden() && this.pending) this.fire();
  };
}

/** A source of changes that come faster than anybody can read. Everybody who listens says how often is enough. */
export class Pulse {
  private readonly paces = new Map<number, Pace>();

  /** Something changed. */
  changed(): void {
    for (const pace of this.paces.values()) pace.changed();
  }

  /** `subscribe` for useSyncExternalStore, the same function for the same rate. The first change comes through at once and the last one always. */
  at(hz: number): (listener: Listener) => () => void {
    let pace = this.paces.get(hz);
    if (!pace) this.paces.set(hz, (pace = new Pace(hz)));
    return pace.subscribe;
  }
}

/** Calls `send` at most every `interval` ms, always with the last value in the end. */
export function throttled<T extends unknown[]>(send: (...values: T) => void, interval: number): (...values: T) => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let waiting: T | null = null;
  const next = () => {
    timer = undefined;
    if (!waiting) return;
    const values = waiting;
    waiting = null;
    timer = setTimeout(next, interval);
    send(...values);
  };
  return (...values) => {
    waiting = values;
    if (timer === undefined) next();
  };
}
