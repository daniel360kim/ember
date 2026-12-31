/** Seconds that the picture is behind the data, so that the next sample is there when it is needed. */
const DELAY = 0.06;
const LONGEST_DELAY = 0.3;
/** Of the way to where the clock should be, per second. */
const PULL = 4;
/** Further away than this, s, it jumps. */
const JUMP = 0.5;

/**
 * Turns samples that arrive in bunches into a time that runs evenly, a little behind the newest sample. It never runs
 * past the data, and follows a replay at any speed.
 */
export class SmoothClock {
  private newest = NaN;
  private arrival = 0;
  /** Seconds of data per second on the wall. */
  private rate = 1;
  /** Usual time between two bunches, s. */
  private gap = 0.02;
  private shown = NaN;
  private drawn = 0;

  reset(): void {
    this.newest = this.shown = NaN;
    this.rate = 1;
    this.gap = 0.02;
  }

  /** The newest sample is now that of time `t`. `now` in ms. */
  arrived(t: number, now: number): void {
    const elapsed = (now - this.arrival) / 1000;
    if (t > this.newest && elapsed > 0.001 && elapsed < 1) {
      this.rate += 0.1 * (Math.min((t - this.newest) / elapsed, 20) - this.rate);
      this.gap += 0.1 * (elapsed - this.gap);
    }
    this.newest = t;
    this.arrival = now;
  }

  /** The time to show at `now`, ms; NaN while there is nothing to show. */
  at(now: number): number {
    if (Number.isNaN(this.newest)) return NaN;
    // A replay at another speed than 1 is rare, and small differences are noise.
    const rate = Math.abs(this.rate - 1) < 0.15 ? 1 : this.rate;
    const delay = Math.min(Math.max(DELAY, 1.5 * this.gap), LONGEST_DELAY) * rate;
    const target = Math.min(this.newest + ((now - this.arrival) / 1000) * rate - delay, this.newest);
    const elapsed = Math.min((now - this.drawn) / 1000, 0.1);
    this.drawn = now;
    if (!(Math.abs(target - this.shown) < JUMP * Math.max(1, rate))) this.shown = target;
    else {
      const even = this.shown + elapsed * rate;
      this.shown = Math.max(this.shown, even + (target - even) * Math.min(1, PULL * elapsed));
    }
    this.shown = Math.min(this.shown, this.newest);
    return this.shown;
  }
}
