import type { CSSProperties } from "react";
import { formatQuantity } from "../../../lib/format";
import { CloseIcon, IconButton, StatusDot, tip } from "../../../ui";
import { METRICS, type Metric } from "./metrics";
import { alike, limitText, priceOf, stateOf, upper, type Design, type Study, type StudyLimit } from "./study";
import styles from "./study.module.css";

interface ComparisonProps {
  study: Study;
  /** The design next to the rocket as it is. */
  number: number;
  onBest: () => void;
}

/** Dimensions and flight of a design, next to those of the rocket as it is. */
export function Comparison({ study, number, onBest }: ComparisonProps) {
  const { designs, variables, limits, best, objective } = study;
  const [before, after] = [designs[0]!, designs[number]!];
  // The goal comes first, then what is limited, then what else is different.
  const weight = (m: Metric) => (m === objective.metric ? 0 : limits.some((l) => l.metric === m) ? 1 : 2);
  const metrics = (Object.keys(METRICS) as Metric[]).filter((m) => weight(m) < 2 || before.metrics[m] !== after.metrics[m]).sort((a, b) => weight(a) - weight(b));
  return (
    <table className={styles.comparison}>
      <thead>
        <tr>
          <th scope="col" className="section">Dimensions</th>
          <th scope="col">As it is</th>
          <th scope="col">
            {number === best ? (
              "Best"
            ) : (
              <span className={styles.picked}>
                {number === 0 ? "As it is" : `Design ${number}`}
                <IconButton icon={CloseIcon} label="Back to the best design" size="sm" onClick={onBest} />
              </span>
            )}
          </th>
          <th scope="col" className={styles.last}>In the range searched</th>
        </tr>
      </thead>
      <tbody>
        {variables.map(({ label, low, high, ...meta }, i) => {
          const pair = [before, after].map((d) => d.values[i]!);
          const [was, is] = alike(pair, meta, 3);
          const place = (v: number) => (v - low) / (high - low);
          return (
            <tr key={meta.path}>
              <th scope="row">{upper(label)}</th>
              <td className="num">{was}</td>
              <td className="num">{is}</td>
              <td className={styles.last} {...tip(`${formatQuantity(low, meta, 3)} to ${formatQuantity(high, meta, 3)}`)}>
                <span className={styles.track}>
                  {pair.map((value, k) => (
                    <span key={k} style={{ "--at": place(value) } as CSSProperties} />
                  ))}
                </span>
              </td>
            </tr>
          );
        })}
      </tbody>
      <tbody>
        <tr>
          <th scope="rowgroup" colSpan={3} className="section">What they do</th>
          <th className={styles.last}>{limits.length > 0 && "Limit"}</th>
        </tr>
        {metrics.map((metric) => {
          const { label, hint, meta } = METRICS[metric];
          const [was, is] = alike([before.metrics[metric], after.metrics[metric]], meta, metric === "mass" || metric === "length" ? 4 : 3);
          return (
            <tr key={metric}>
              <th scope="row" {...tip(hint)}>{label}</th>
              <td className="num">{was}</td>
              <td className="num">{is}</td>
              <td className={styles.last}>
                {limits.filter((l) => l.metric === metric).map((limit) => (
                  <LimitCell key={limitText(limit)} limit={limit} design={after} goal={objective.metric} />
                ))}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

const TONES = { kept: "ok", touched: "warn", broken: "danger", unknown: "neutral" } as const;

function LimitCell({ limit, design, goal }: { limit: StudyLimit; design: Design; goal: Metric }) {
  const state = stateOf(limit, design);
  const price = priceOf(limit, goal);
  return (
    <span className={styles.limitCell} {...tip({ kept: "Kept with something to spare", touched: "Kept with nothing to spare", broken: "Not kept", unknown: undefined }[state])}>
      <StatusDot tone={TONES[state]}>{limitText(limit)}</StatusDot>
      {price && (
        <span className="dim">
          {price.step} costs {price.gain}
        </span>
      )}
    </span>
  );
}
