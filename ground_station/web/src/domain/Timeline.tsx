import type { CSSProperties } from "react";
import { cx } from "@studio/lib/dom";
import { tip } from "@studio/ui";
import type { Phase } from "../api/types";
import { lasted, sinceLaunch } from "./format";
import { FLIGHT_PHASES, PHASES, toneColor } from "./phases";
import styles from "./timeline.module.css";

export interface Stage {
  phase: Phase;
  /** Session time at which it began, null when it has not. */
  began: number | null;
  /** How long it lasted, or has lasted so far. */
  seconds: number | null;
  state: "past" | "now" | "ahead" | "skipped";
}

/**
 * The phases of a flight in order, with those that have not come yet. A phase of which nothing was heard, though a
 * later one was, counts as skipped: the apogee nearly always, because it lasts less than the time between two frames. `now` is the present time, or null for a flight that is over.
 */
export function stagesOf(phases: readonly { phase: Phase; t: number }[], now: number | null): Stage[] {
  const order: Phase[] = phases.some((p) => p.phase === "ERROR") ? [...FLIGHT_PHASES, "ERROR"] : [...FLIGHT_PHASES];
  // After disarming, a phase comes a second time: what counts is the last one, and what followed it.
  const from = phases.findLastIndex((p) => p.phase === "IDLE");
  const heard = phases.slice(Math.max(0, from));
  const last = heard.at(-1);
  const reached = last ? order.indexOf(last.phase) : -1;
  return order.map((phase, i) => {
    const at = heard.findLastIndex((p) => p.phase === phase);
    if (at < 0) {
      // A board with a fault has not flown, and the station forgets the waiting on the ground with the arming.
      const flew = i < reached && last?.phase !== "ERROR";
      return { phase, began: null, seconds: null, state: !flew ? "ahead" : phase === "IDLE" ? "past" : "skipped" };
    }
    const began = heard[at]!.t;
    const end = heard[at + 1]?.t ?? now;
    return { phase, began, seconds: end === null ? null : Math.max(0, end - began), state: at === heard.length - 1 && now !== null ? "now" : "past" };
  });
}

interface TimelineProps {
  /** `board.phases`, or those of a recorded flight. */
  phases: readonly { phase: Phase; t: number }[];
  /** Session time now, `board.t`. Null for a recorded flight. */
  now?: number | null;
  /** Time of the playback of a recorded flight: the phase it is in is marked. */
  at?: number | null;
  /** Calls back with the time at which a phase began, to go there in a recording. */
  onPick?: (t: number) => void;
  className?: string;
}

/** Where the flight is, when each phase began, counted from the launch, and how long it lasted. */
export function Timeline({ phases, now = null, at = null, onPick, className }: TimelineProps) {
  const stages = stagesOf(phases, now);
  const played = at === null ? undefined : stages.findLast((s) => s.began !== null && s.began <= at)?.phase;
  const launch = stages.find((s) => s.phase === "BOOST")?.began ?? null;
  return (
    <ol className={cx(styles.timeline, className)} aria-label="Phases of the flight">
      {stages.map(({ phase, began, seconds, state }) => {
        const { word, tone, about } = PHASES[phase];
        const content = (
          <>
            <span className={styles.bar} />
            <span className={styles.word}>{word}</span>
            <span className={cx("num", styles.seconds)}>{state === "skipped" ? "passed" : seconds === null ? "" : lasted(seconds)}</span>
            <span className={cx("num", styles.began)}>{began !== null && launch !== null && phase !== "IDLE" && phase !== "ARMED" ? sinceLaunch(began - launch) : ""}</span>
          </>
        );
        return (
          <li key={phase} data-state={state} data-played={phase === played || undefined} aria-current={state === "now" || phase === played ? "step" : undefined} style={{ "--tone": tone === "neutral" && state === "now" ? "var(--text)" : toneColor(tone) } as CSSProperties} {...tip(about)}>
            {onPick && began !== null ? (
              <button type="button" onClick={() => onPick(began)}>
                {content}
              </button>
            ) : (
              <div>{content}</div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
