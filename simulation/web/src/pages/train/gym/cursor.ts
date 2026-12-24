import { useEffect } from "react";
import { useLatest } from "../../../lib/dom";
import { usePlayback, type Playback } from "../../../playback";

/** The recorded iteration closest to a place on the axis. */
export const closestTo = (iterations: readonly number[], at: number): number | null =>
  iterations.reduce<number | null>((best, i) => (best === null || Math.abs(i - at) < Math.abs(best - at) ? i : best), null);

/** The iteration on screen as a clock, for charts to show it and to move it with a click. It stops only where flights were recorded. */
export function useCursor(iterations: readonly number[], shown: number | null, show: (iteration: number) => void): Playback {
  const last = iterations.at(-1) ?? 0;
  const cursor = usePlayback(0, last);
  const latest = useLatest({ iterations, shown, show });
  useEffect(() => {
    if (shown !== null) cursor.seek(shown);
  }, [cursor, shown, last]);
  useEffect(
    () =>
      cursor.onTime((at) => {
        const { iterations: recorded, shown: now, show: go } = latest.current;
        const closest = closestTo(recorded, at);
        if (at === now || closest === null) return;
        if (closest === now) cursor.seek(now);
        else go(closest);
      }),
    [cursor, latest],
  );
  return cursor;
}
