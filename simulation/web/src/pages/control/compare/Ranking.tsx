import type { CSSProperties, KeyboardEvent } from "react";
import { controllerText } from "../../../domain/controllers";
import { cx } from "../../../lib/dom";
import { formatNumber, plural } from "../../../lib/format";
import { unitLabel } from "../../../lib/units";
import { tip } from "../../../ui";
import styles from "../control.module.css";
import type { Comparison, Contender } from "./comparison";
import { bestIn, type Ranked } from "./ranking";

interface RankingProps {
  comparison: Comparison;
  all: readonly Ranked[];
  picked: Ranked;
  onPick: (name: string) => void;
}

/** Medians shown in the table, with what the numbers mean. */
const COLUMNS: { measure: string; header: string; hint: string }[] = [
  { measure: "tilt_rms_deg", header: "RMS tilt", hint: "Root mean square of the angle from upright, from leaving the pad to burnout" },
  { measure: "tilt_max_deg", header: "Largest tilt", hint: "Largest angle from upright between leaving the pad and burnout" },
  { measure: "tilt_end_deg", header: "At burnout", hint: "Tilt when the motor stops. From then on nothing can steer." },
  { measure: "gimbal_rms_deg", header: "Nozzle angle", hint: "Root mean square of the nozzle angle: how much of the thrust goes into steering" },
  { measure: "gimbal_speed_deg_s", header: "Nozzle speed", hint: "Mean speed of the nozzle: how hard the servos work" },
  { measure: "apogee", header: "Apogee", hint: "A rocket that flies straighter gets higher" },
];

/** Who is best, by the median of all flights. A click on a row looks at that controller below. */
export function Ranking({ comparison, all, picked, onPick }: RankingProps) {
  const columns = COLUMNS.filter(({ measure }) => comparison.measures[measure]);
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
            <th scope="col" {...tip("Share of the flights in which the rocket did not turn over")}>Held until burnout</th>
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
                <Held contender={r.contender} lowest={lowest} />
              </td>
              {columns.map(({ measure }) => {
                const spread = r.contender.numbers[measure] ?? {};
                const best = bestIn(comparison, measure, comparison.measures[measure]!).has(r.contender.name);
                return (
                  <td key={measure} className={cx("num", styles.right, best && styles.best)}>
                    {formatNumber(spread.p50, 3)}
                    <small>{formatNumber(comparison.measures[measure]!.better > 0 ? spread.p5 : spread.p95, 3)}</small>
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
  const text = controllerText(controller);
  return name.includes(text) || text === name ? "" : text;
}

/** Share of flights held, with its confidence interval as a bar. */
function Held({ contender: { held }, lowest }: { contender: Contender; lowest: number }) {
  const place = (share: number) => (share - lowest) / (1 - lowest);
  const [low, high] = held.interval;
  return (
    <span className={styles.held}>
      <span className="num">
        {formatNumber(100 * held.rate, 3)} %
        <small>
          {formatNumber(100 * low, 3)} to {formatNumber(100 * high, 3)}
        </small>
      </span>
      <span className={styles.interval} style={{ "--low": place(low), "--high": place(high), "--at": place(held.rate) } as CSSProperties} />
    </span>
  );
}
