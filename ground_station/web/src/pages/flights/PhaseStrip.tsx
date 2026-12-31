import { tip } from "@studio/ui";
import type { FlightInfo } from "@/api/types";
import { lasted } from "@/domain/format";
import { FLIGHT_PHASES, PHASES, toneColor } from "@/domain/phases";
import { stagesOf } from "@/domain/Timeline";
import styles from "./flights.module.css";
import { legsOf } from "./legs";

/** How far the first flight in a file got: a dash for each phase from arming to landing, and if there is room the last one in a word. */
export function PhaseStrip({ flight, word }: { flight: FlightInfo; word: boolean }) {
  const { phases } = legsOf(flight.phases, flight.seconds)[0]!;
  const stages = stagesOf(phases, null).filter((s) => s.phase !== "IDLE" && FLIGHT_PHASES.includes(s.phase));
  const last = phases.at(-1)?.phase;
  if (!last) return null;
  const about = stages.filter((s) => s.began !== null).map((s) => `${PHASES[s.phase].word}${s.seconds === null ? "" : ` ${lasted(s.seconds)}`}`);
  return (
    <span className={styles.phases} {...tip(about.join(", ") || "Never armed")}>
      <span className={styles.strip} aria-hidden>
        {stages.map(({ phase, state }) => (
          <span key={phase} data-state={state} style={{ background: state === "past" ? toneColor(PHASES[phase].tone) : undefined }} />
        ))}
      </span>
      {word && <span className="truncate">{PHASES[last].word}</span>}
    </span>
  );
}
