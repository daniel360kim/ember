import type { CSSProperties, KeyboardEvent } from "react";
import { MAX_TILT } from "../../../domain/figures";
import { cx } from "../../../lib/dom";
import { decimalsFor, formatFixed, plural } from "../../../lib/format";
import { unitLabel } from "../../../lib/units";
import { tip } from "../../../ui";
import styles from "../control.module.css";
import { designText } from "../design/kinds";
import { angleOf, type Comparison, type Contender } from "./comparison";
import { bestIn, heldText, type Ranked } from "./ranking";

interface RankingTableProps {
  comparison: Comparison;
  /** Angle beyond which a rocket was not held any more, deg. */
  within: number;
  all: readonly Ranked[];
  picked: Ranked;
  onPick: (name: string) => void;
}

/** Medians shown in the table, with what the numbers mean. */
const COLUMNS: { measure: string; header: string; hint: string }[] = [
  { measure: "tilt_rms_deg", header: "RMS tilt", hint: "Root mean square of the angle from upright, from leaving the pad to burnout" },
  { measure: "tilt_max_deg", header: "Max tilt", hint: MAX_TILT },
  { measure: "tilt_end_deg", header: "At burnout", hint: "Tilt when the motor stops. From then on nothing can steer." },
  { measure: "error_rms_deg", header: "RMS error", hint: "Root mean square of the angle between the nose and where the guidance wants it, from leaving the pad to burnout" },
  { measure: "error_max_deg", header: "Max error", hint: "Largest angle between the nose and where the guidance wants it, from leaving the pad to burnout" },
  { measure: "error_end_deg", header: "At burnout", hint: "Angle between the nose and where the guidance wants it when the motor stops. From then on nothing can steer." },
  { measure: "gimbal_rms_deg", header: "Nozzle angle", hint: "Root mean square of the nozzle angle: how much of the thrust goes into steering" },
  { measure: "gimbal_speed_deg_s", header: "Nozzle speed", hint: "Mean speed of the nozzle: how hard the servos work" },
  { measure: "apogee", header: "Apogee", hint: "A rocket that flies straighter gets higher" },
];

/** Who is best, by the median of all flights. A click on a row looks at that controller below. */
export function RankingTable({ comparison, within, all, picked, onPick }: RankingTableProps) {
  /** The usual flight, and one that only one in twenty is worse than. */
  const spreadOf = ({ numbers }: Contender, measure: string) => {
    const spread = numbers[measure] ?? {};
    return { median: spread.p50, worse: comparison.measures[measure]!.better > 0 ? spread.p5 : spread.p95 };
  };
  const columns = COLUMNS.filter(({ measure }) => comparison.measures[measure]).map((column) => {
    const spreads = all.map(({ contender }) => spreadOf(contender, column.measure));
    return { ...column, decimals: { median: decimalsFor(spreads.map((s) => s.median)), worse: decimalsFor(spreads.map((s) => s.worse)) } };
  });
  const whole = all.every(({ contender }) => Number.isInteger(100 * contender.held.rate));
  const lowest = Math.max(0, Math.min(0.97, ...all.map(({ contender }) => contender.held.interval[0])) - 0.01);
  const move = (event: KeyboardEvent) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = all[(all.indexOf(picked) + step + all.length) % all.length]!;
    onPick(next.contender.name);
  };
  return (
    <>
      <table className={styles.rankTable} tabIndex={0} onKeyDown={move} aria-label="Ranking">
        <thead>
          <tr>
            <th scope="col">Controller</th>
            <th scope="col" {...tip(heldText(angleOf(comparison.measures), within))}>{angleOf(comparison.measures) === "tilt" ? "Held upright" : "Held on course"}</th>
            {columns.map(({ measure, header, hint }) => (
              <th key={measure} scope="col" className={styles.right} {...tip(hint)}>
                {header}, {unitLabel(comparison.measures[measure]!.unit)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {all.map((r) => (
            <tr key={r.contender.name} aria-selected={r === picked} onClick={() => onPick(r.contender.name)}>
              <th scope="row">
                <span className={styles.contender}>
                  <span className={styles.dot} style={{ background: r.color }} />
                  <span className="truncate">{r.contender.name}</span>
                  <small className="truncate">{settingsText(r.contender)}</small>
                </span>
              </th>
              <td>
                <Held contender={r.contender} lowest={lowest} decimals={whole ? 0 : 1} />
              </td>
              {columns.map(({ measure, decimals }) => {
                const { median, worse } = spreadOf(r.contender, measure);
                const best = bestIn(comparison, measure, comparison.measures[measure]!).has(r.contender.name);
                return (
                  <td key={measure} className={cx("num", styles.right, best && styles.best)}>
                    {formatFixed(median, decimals.median)}
                    <small>{formatFixed(worse, decimals.worse)}</small>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className={styles.rankNote}>Medians of {plural(comparison.flights, "flight")}. One flight in twenty is worse than the small number below. The share held lies in the small range with 95 % confidence.</p>
    </>
  );
}

/** The gains, unless the name says them already. */
function settingsText({ name, controller }: Contender): string {
  const text = designText(controller);
  return name.includes(text) || text === name ? "" : text;
}

/** Share of flights held, with its confidence interval as a bar. */
function Held({ contender: { held }, lowest, decimals }: { contender: Contender; lowest: number; decimals: number }) {
  const place = (share: number) => (share - lowest) / (1 - lowest);
  const [low, high] = held.interval;
  return (
    <span className={styles.held}>
      <span className="num">
        {formatFixed(100 * held.rate, decimals)} %
        <small>
          {formatFixed(100 * low, 1)} to {formatFixed(100 * high, 1)}
        </small>
      </span>
      <span className={styles.interval} style={{ "--low": place(low), "--high": place(high), "--at": place(held.rate) } as CSSProperties} />
    </span>
  );
}
