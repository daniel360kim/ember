import { useEffect, useState } from "react";
import type { Playback } from "../../../playback";
import { useLatest } from "../../../lib/dom";

/** The evaluation after this one; null after the last. */
export function nextOf(iterations: readonly number[], shown: number | null): number | null {
  return iterations.find((i) => shown === null || i > shown) ?? null;
}

interface TourStop {
  shown: number | null;
  chosen: boolean;
  ready: boolean;
  show: (iteration: number) => void;
}

/**
 * Plays the flights of one evaluation after the other. The clock is not told to loop meanwhile, but starts over
 * with every evaluation. `chosen`: somebody has picked the iteration shown. `ready`: its flights are on screen.
 */
export function useTour(playback: Playback, iterations: readonly number[], { shown, chosen, ready, show }: TourStop): { touring: boolean; toggle: () => void } {
  const [touring, setTouring] = useState(false);
  /** The clip is over and the next flights are being loaded. */
  const [waiting, setWaiting] = useState(false);
  const latest = useLatest({ iterations, shown, show });
  useEffect(() => {
    if (!touring) return;
    return playback.store.subscribe((now, before) => {
      if (now.playing || !before.playing || now.time < now.end) return;
      const next = nextOf(latest.current.iterations, latest.current.shown);
      if (next === null) {
        setTouring(false);
        return;
      }
      latest.current.show(next);
      setWaiting(true);
    });
  }, [touring, playback, latest]);
  useEffect(() => {
    if (!waiting || !ready) return;
    setWaiting(false);
    playback.seek(0);
    playback.play();
  }, [waiting, ready, shown, playback]);
  const toggle = () => {
    if (touring) {
      setTouring(false);
      playback.setLoop(true);
      return;
    }
    // From the beginning, unless somebody has gone to some point of it.
    if ((!chosen || nextOf(iterations, shown) === null) && iterations[0] !== undefined) show(iterations[0]);
    setTouring(true);
    playback.setLoop(false);
    setWaiting(true);
  };
  return { touring, toggle };
}
