import type { CSSProperties } from "react";
import { decimalsFor, formatFixed, formatNumber } from "../../../lib/format";
import { SERIES } from "../../../lib/theme";
import { displayUnit, unitLabel } from "../../../lib/units";
import { StatusDot, tip } from "../../../ui";
import type { Against } from "../compare/ranking";
import styles from "../control.module.css";
import { fieldName } from "../design/names";
import { comparisonRows, type Row, type TuneSummary } from "./tuning";

const VERDICTS = { better: { tone: "ok", label: "better" }, worse: { tone: "warn", label: "worse" }, chance: { tone: "neutral", label: "could be chance" } } as const;

/** The gains and what they do, before and after. */
export function Found({ summary, versus }: { summary: TuneSummary; versus: Against | null }) {
  const { flown, margins } = comparisonRows(summary, versus);
  return (
    <div className={styles.found}>
      <table>
        <thead>
          <tr>
            <th scope="col" className="section">Gains</th>
            <th scope="col">Before</th>
            <th scope="col">After</th>
            <th scope="col" className={styles.searched}>In the range searched</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(summary.gains).map(([name, g], i) => {
            const place = (v: number) => (g.low > 0 ? Math.log(v / g.low) / Math.log(g.high / g.low) : (v - g.low) / (g.high - g.low));
            return (
              <tr key={name}>
                <th scope="row">
                  <span className={styles.dot} style={{ background: SERIES[i] }} /> {fieldName(summary.controller.type, name)}
                </th>
                <td className="num">{formatNumber(g.before, 3)}</td>
                <td className="num">{formatNumber(g.after, 3)}</td>
                <td className={styles.searched} {...tip(`${formatNumber(g.low, 2)} to ${formatNumber(g.high, 2)}`)}>
                  <span className={styles.track}>
                    {[g.before, g.after].map((value, i) => (
                      <span key={i} style={{ "--at": place(value) } as CSSProperties} />
                    ))}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
        {flown.length > 0 && <Rows title="In 200 new flights" rows={flown} />}
        <Rows title="Margins of the nominal rocket" rows={margins} />
      </table>
    </div>
  );
}

function Rows({ title, rows }: { title: string; rows: readonly Row[] }) {
  return (
    <tbody>
      <tr>
        <th colSpan={4} className="section">
          {title}
        </th>
      </tr>
      {rows.map(({ id, label, hint, unit: meta, before, after, verdict }) => {
        const { unit, scale } = displayUnit(meta);
        const pair = [before, after].map((v) => (v === null ? null : v * scale));
        return (
          <tr key={id}>
            <th scope="row" {...tip(hint)}>{label}</th>
            {pair.map((value, i) => (
              <td key={i} className="num">
                {formatFixed(value, decimalsFor(pair))}
                {unit !== "deg" && " "}
                {unitLabel(unit)}
              </td>
            ))}
            <td className={styles.searched}>{verdict && <StatusDot tone={VERDICTS[verdict].tone}>{VERDICTS[verdict].label}</StatusDot>}</td>
          </tr>
        );
      })}
    </tbody>
  );
}
