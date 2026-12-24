import { cx } from "../../../lib/dom";
import { formatFixed, formatNumber } from "../../../lib/format";
import type { Flight } from "../../../state/flights";
import type { Tone } from "../../../ui";
import styles from "../deploy.module.css";
import type { Finding } from "./states";

interface Entry {
  state: string;
  /** s; null for a state that was not entered. */
  time: number | null;
  /** m above ground, null on it. */
  altitude: number | null;
  speed: number;
  /** How far from what really happened. */
  lag: string;
  tone: Tone;
  remark: string;
}

/** The names of the flight computer for what it takes note of. */
const EVENTS: Record<Finding["event"], string> = { launch: "liftoff", burnout: "burnout", top: "the top", landing: "touchdown" };

/** Every state of the firmware, in its order. */
function entriesOf(flight: Flight, findings: readonly Finding[]): Entry[] {
  const at = (state: string) => flight.events.find((e) => e.name === "flight_computer" && e.detail === state);
  const plain = (state: string, remark: string): Entry => {
    const event = at(state);
    return { state, time: event?.time ?? null, altitude: event ? flight.heightAt(event) : null, speed: event?.speed ?? NaN, lag: "", tone: "neutral", remark };
  };
  const judged = findings.map((f): Entry => ({ ...plain(f.state, f.remark), tone: f.tone, lag: f.lag && (f.lag.endsWith("later") ? `${f.lag.replace(/later$/, "after")} ${EVENTS[f.event]}` : f.lag) }));
  const opened = flight.events.find((e) => e.name === "deploy");
  const descent = plain("DESCENT", opened ? `The ${opened.detail || "canopy"} opens at ${formatFixed(opened.time, 2)} s.` : "Nothing opens.");
  return [plain("IDLE", "Until it is armed on the pad, before all this begins."), plain("ARMED", "It waits for the launch, with the nozzle centred."), ...judged.slice(0, 3), descent, judged[3]!];
}

/** What the flight computer went through, state by state, and how far that was from the truth. */
export function StateLog({ flight, findings }: { flight: Flight; findings: readonly Finding[] }) {
  return (
    <ol className={styles.states} aria-label="States of the flight computer">
      {entriesOf(flight, findings).map(({ state, time, altitude, speed, lag, tone, remark }) => (
        <li key={state} data-missing={(time === null && state !== "IDLE") || undefined}>
          <span className="num">{time === null ? "" : `${formatFixed(time, 2)} s`}</span>
          <strong className="num">{state}</strong>
          <span className="num dim">{altitude === null ? "" : `${formatNumber(altitude, 3)} m`}</span>
          <span className="num dim">{speed > 0.05 ? `${formatNumber(speed, 2)} m/s` : ""}</span>
          {lag && <span className={cx(styles.lag, styles[tone])}>{lag}</span>}
          {remark && <p>{remark}</p>}
        </li>
      ))}
    </ol>
  );
}
