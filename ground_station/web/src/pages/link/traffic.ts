import { useMemo, useSyncExternalStore } from "react";
import type { FrameRow } from "@/api/types";
import { useFrames } from "@/live";
import { Log } from "@/live/log";
import { frames } from "@/live/store";
import { isPeriodic } from "./messages";

/** Often enough to follow, and seldom enough to read. */
const HZ = 5;

/** The last 5000 messages are only three quarters of a minute of telemetry. What was asked and answered is kept for longer. */
const rare = new Log<FrameRow>(2000);
frames.pulse.at(HZ)(() => rare.append(frames.rows.filter((frame) => !isPeriodic(frame))));

/** Every message that is still known, oldest first. While a component uses this, the station sends them. */
export function useTraffic(): readonly FrameRow[] {
  const recent = useFrames(true, HZ);
  const older = useSyncExternalStore(rare.pulse.at(HZ), () => rare.rows);
  return useMemo(() => {
    const first = recent[0]?.n ?? Infinity;
    return [...older.filter((frame) => frame.n < first), ...recent];
  }, [older, recent]);
}
