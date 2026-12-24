import { useState, type CSSProperties } from "react";
import { formatNumber, plural, sentence } from "../../../lib/format";
import { unitLabel } from "../../../lib/units";
import { Select, StatusDot, tip } from "../../../ui";
import styles from "../control.module.css";
import type { Comparison } from "./comparison";
import { against, SURE, type Against, type Ranked } from "./ranking";

/** The marked controller against each of the others, flight by flight. */
export function Differences({ comparison, all, picked }: { comparison: Comparison; all: readonly Ranked[]; picked: Ranked }) {
  const [measure, setMeasure] = useState(Object.keys(comparison.measures)[0]!);
  const { name } = picked.contender;
  const pairs = against(comparison.pairs, name);
  const info = comparison.measures[measure]!;
  const reach = Math.max(...pairs.map((p) => p.difference(measure)).flatMap((d) => (d ? [Math.abs(d.low), Math.abs(d.high)] : [])), 1e-9);
  const options = Object.entries(comparison.measures).map(([value, m]) => ({ value, label: m.label }));
  const unit = unitLabel(info.unit);
  return (
    <section className={styles.differences}>
      <header>
        <h3 className="section">{name} against the others</h3>
        <Select size="sm" aria-label="What is compared" options={options} value={measure} onChange={setMeasure} searchable={false} />
      </header>
      {pairs.length === 0 && <p className={styles.hint}>There is nobody else.</p>}
      <ul>
        {pairs.map((p) => {
          const d = p.difference(measure);
          const sure = d !== null && (d.low > 0 || d.high < 0);
          const good = d !== null && d.mean * info.better > 0;
          return (
            <li key={p.other}>
              <span className={styles.versus}>
                <span className={styles.dot} style={{ background: all.find((r) => r.contender.name === p.other)?.color }} />
                <span className="truncate">{p.other}</span>
              </span>
              {d ? (
                <>
                  <span className={styles.forest} aria-hidden data-tone={!sure ? "open" : good ? "ok" : "warn"} style={{ "--low": d.low / reach, "--high": d.high / reach, "--at": d.mean / reach } as CSSProperties}>
                    <span />
                    <span />
                  </span>
                  <span className="num" {...tip(`${formatNumber(d.low, 3)} to ${formatNumber(d.high, 3)} with 95 % confidence, over the ${p.both} flights that both held`)}>
                    {signed(d.mean)}
                    {unit && (unit === "°" ? unit : ` ${unit}`)}
                  </span>
                  <span>{sure ? <StatusDot tone={good ? "ok" : "warn"}>{good ? "better" : "worse"}</StatusDot> : <StatusDot tone="neutral">no difference</StatusDot>}</span>
                </>
              ) : (
                <span className={styles.noPair}>Too few flights that both held</span>
              )}
              <p>{flightsText(p, d?.betterShare ?? null)}</p>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

const signed = (v: number): string => `${v > 0 ? "+" : v < 0 ? "−" : ""}${formatNumber(Math.abs(v), 2)}`;

/** "Holds 4 flights that PID loses, which could be chance. Better in 95 % of the flights that both hold." */
export function flightsText({ onlyThis, onlyOther, other, chance }: Against, share: number | null): string {
  const flights = (n: number) => plural(n, "flight");
  const held = [
    ...(onlyThis > 0 ? [`holds ${flights(onlyThis)} that ${other} loses`] : []),
    ...(onlyOther > 0 ? [`loses ${flights(onlyOther)} that ${onlyThis > 0 ? "it" : other} holds`] : []),
  ].join(" and ");
  const first = held ? `${sentence(held)}, which ${chance < SURE ? "is not" : "could be"} chance.` : "Both hold the same flights.";
  return share === null ? first : `${first} Better in ${formatNumber(100 * share, 2)} % of the flights that both hold.`;
}
