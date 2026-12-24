import { useEffect, useRef, useState } from "react";
import type { Playback } from "../../../playback";
import { useSceneFrame, useSceneView } from "../../../scene";
import type { Fineness } from "./crowdGeometry";

/** From coarse to fine. Close up, a rocket is drawn with its real shape anyway. */
const FINENESS: readonly Fineness[] = [{ around: 6, along: 7 }, { around: 8, along: 12 }, { around: 12, along: 18 }, { around: 16, along: 28 }];
/** Triangles of all bodies together. */
const BUDGET = 260_000;

/** How finely each of so many rockets can be drawn. `thrift`: steps below that. */
export function finenessFor(count: number, thrift: number): Fineness {
  const triangles = ({ around, along }: Fineness) => 2 * around * along * count;
  const best = Math.max(0, FINENESS.findLastIndex((f) => triangles(f) <= BUDGET));
  return FINENESS[Math.max(0, best - 2 * thrift)]!;
}

/** ms from one frame to the next that still looks like motion. */
const SLOW = 42;
const FRAMES = 20;
const MOST_THRIFTY = 2;

/** Middle of the last times between two frames, and whether that is too long. */
export class FrameClock {
  private readonly gaps: number[] = [];
  private before: number | null = null;

  /** Returns the typical gap, ms, once enough frames have been seen, and begins again. */
  tick(now: number): number | null {
    if (this.before !== null) this.gaps.push(now - this.before);
    this.before = now;
    if (this.gaps.length < FRAMES) return null;
    const typical = this.gaps.sort((a, b) => a - b)[FRAMES >> 1]!;
    this.gaps.length = 0;
    return typical;
  }

  /** A pause is not a slow frame. */
  rest(): void {
    this.before = null;
  }
}

/**
 * Watches how fast the frames follow each other while the clock runs, and says how much to save: 0 is
 * everything, 1 without shadows and extra pixels, 2 with coarser rockets as well. `scene`: another one starts afresh.
 */
export function useThrift(playback: Playback, scene: string): number {
  const view = useSceneView();
  const [found, setFound] = useState({ scene, thrift: 0 });
  const thrift = found.scene === scene ? found.thrift : 0;
  const clock = useRef(new FrameClock());
  useSceneFrame(() => {
    if (!playback.playing) return clock.current.rest();
    const typical = clock.current.tick(performance.now());
    if (typical !== null && typical > SLOW && thrift < MOST_THRIFTY) setFound({ scene, thrift: thrift + 1 });
  });
  useEffect(() => {
    view.economise(thrift > 0);
    return () => view.economise(false);
  }, [view, thrift]);
  return thrift;
}
