import type { ReactNode } from "react";
import { formatFixed, formatNumber, sentence } from "../../../lib/format";
import { Button, StatusDot, tip } from "../../../ui";
import styles from "../control.module.css";
import { canSteer, type Trial } from "../data";
import type { Kick } from "./kick";
import { CALM, LOST, type Response } from "./response";
import type { Judged } from "./TrialView";

interface ResponseTableProps {
  trials: readonly Trial[];
  judged: readonly Judged[];
  kick: Kick;
  /** Of the nozzle, deg. */
  limit: number;
}

interface Column {
  header: string;
  hint: string;
  cell: (response: Response) => ReactNode;
}

const value = (text: string, unit: string) => (
  <>
    {text}
    <span className="dim">{unit}</span>
  </>
);
const degrees = (deg: number) => value(formatFixed(deg, 1), "°");

function columnsFor({ tiltDeg, gust }: Kick, limit: number): Column[] {
  return [
    ...(tiltDeg > 0 ? [{ header: "Overshoot", hint: "How far it swings beyond upright on its way back from the starting tilt", cell: (r: Response) => degrees(r.overshoot) }] : []),
    ...(gust > 0 ? [{ header: "Tilt by the gust", hint: "Largest angle from vertical after the gust has come", cell: (r: Response) => degrees(r.gusted) }] : []),
    { header: "Calm after", hint: `Seconds after ignition from which on it stays within ${CALM}° of vertical`, cell: (r) => (r.settled === null ? "never" : value(formatFixed(r.settled, 1), " s")) },
    { header: "RMS tilt", hint: "Root mean square of the angle from vertical", cell: (r) => degrees(r.rms) },
    { header: "Nozzle used", hint: `Largest deflection asked for, of the ${formatNumber(limit)}° there are`, cell: (r) => degrees(r.deflection) },
    { header: "At the stop", hint: "Share of the time in which the nozzle was asked for all it has", cell: (r) => value(formatFixed(100 * r.atStop, 0), " %") },
  ];
}

/** What the kick did under each controller on screen, or why that is not known yet. */
export function ResponseTable({ trials, judged, kick, limit }: ResponseTableProps) {
  const columns = columnsFor(kick, limit);
  return (
    <div className={styles.results}>
      <table>
        <thead>
          <tr>
            <th scope="col">Controller</th>
            <th scope="col" {...tip(`Held: it stays within ${LOST}° of vertical until burnout`)}>Until burnout</th>
            {columns.map(({ header, hint }) => (
              <th key={header} scope="col" className={styles.right} {...tip(hint)}>
                {header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {trials.map((trial) => {
            const response = judged.find((j) => j.drawn.id === trial.drawn.id)?.response;
            return (
              <tr key={trial.drawn.id} data-stale={trial.stale || undefined}>
                <th scope="row">
                  <span className={styles.dot} style={{ background: trial.drawn.color }} />
                  <span className="truncate">{trial.drawn.name}</span>
                </th>
                {response && !trial.error ? (
                  <>
                    <td>{response.lostAt === null ? <StatusDot tone="ok">Held</StatusDot> : <StatusDot tone="danger">Lost after {formatFixed(response.lostAt, 1)} s</StatusDot>}</td>
                    {columns.map(({ header, cell }) => (
                      <td key={header} className={`num ${styles.right}`}>
                        {cell(response)}
                      </td>
                    ))}
                  </>
                ) : (
                  <td colSpan={columns.length + 1}>
                    <Missing trial={trial} />
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Missing({ trial: { drawn, error, start } }: { trial: Trial }) {
  if (start) {
    return (
      <span className={styles.slow}>
        <span className="dim">A flight of this one takes 10 to 30 seconds</span>
        <Button size="sm" onClick={start}>
          Fly it
        </Button>
      </span>
    );
  }
  if (error) return <StatusDot tone="danger">{sentence(error.message)}</StatusDot>;
  if (!canSteer(drawn.design)) return <span className="dim">Choose the training that the policy comes from</span>;
  return <StatusDot tone="accent" pulse>Flying</StatusDot>;
}
