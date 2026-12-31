import { useEffect, useRef, useState } from "react";
import type { LinkInfo } from "@/api/types";

export type Damage = LinkInfo["errors"];

export const NO_DAMAGE: Damage = { crc: 0, length: 0, version: 0 };

interface Sample extends Damage {
  /** ms */
  at: number;
}

/** "In the last minute", ms. */
const SPAN = 60_000;

/** The samples with a new one, without those that are no longer needed to know where the last minute began. */
export function withSample(samples: readonly Sample[], damage: Damage, at: number): Sample[] {
  const last = samples.at(-1);
  // Another connection counts from the beginning.
  const restarted = last && (damage.crc < last.crc || damage.length < last.length || damage.version < last.version);
  const kept = restarted ? [{ ...NO_DAMAGE, at }] : samples;
  const begin = kept.findLastIndex((s) => s.at <= at - SPAN);
  return [...kept.slice(Math.max(begin, 0)), { ...damage, at }];
}

/** How many of each have come between the first sample and the last one. */
export function growth(samples: readonly Sample[]): Damage {
  const [first, last] = [samples[0], samples.at(-1)];
  return first && last ? { crc: last.crc - first.crc, length: last.length - first.length, version: last.version - first.version } : NO_DAMAGE;
}

const EVERY = 1000;

/** How many damaged messages of each kind have come in the last minute, or since the page was opened when that is shorter. */
export function useRecentDamage(damage: Damage): Damage {
  const latest = useRef(damage);
  latest.current = damage;
  const samples = useRef<Sample[]>([]);
  const [recent, setRecent] = useState(NO_DAMAGE);
  useEffect(() => {
    const look = () => {
      samples.current = withSample(samples.current, latest.current, performance.now());
      const next = growth(samples.current);
      setRecent((now) => (now.crc === next.crc && now.length === next.length && now.version === next.version ? now : next));
    };
    look();
    const timer = setInterval(look, EVERY);
    return () => clearInterval(timer);
  }, []);
  return recent;
}
