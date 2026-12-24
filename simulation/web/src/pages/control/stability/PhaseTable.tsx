import type { CSSProperties } from "react";
import type { PhaseBudget } from "../../../api/types";
import { MARGINS, toneOf } from "../../../domain/margins";
import { TAKERS } from "../../../domain/stability";
import { formatNumber } from "../../../lib/format";
import { cx } from "../../../lib/dom";
import { tip } from "../../../ui";
import styles from "../control.module.css";

/** Who gains and who takes phase, as bars that start where the one before ends. */
export function PhaseTable({ phase }: { phase: PhaseBudget }) {
  const rows = [
    { name: "Controller", value: phase.controller, hint: "What it gains by reacting to the rate and not only to the tilt." },
    ...(["servo", "delay", "sampling"] as const).map((id) => ({ name: TAKERS[id].label, value: phase[id], hint: TAKERS[id].hint })),
    { name: "Airframe", value: phase.airframe, hint: "Damping by the air and the swing of the motor." },
  ];
  const most = Math.max(phase.controller, phase.margin, 1);
  let sum = 0;
  return (
    <section className={styles.phase}>
      <header>
        <h3 className="section">Where the phase goes</h3>
        <span className="dim">at {formatNumber(phase.frequency / (2 * Math.PI), 2)} Hz, where the loop gain is one</span>
      </header>
      <dl>
        {rows.map(({ name, value, hint }) => {
          const from = sum;
          sum += value;
          return <Row key={name} name={name} hint={hint} value={value} from={Math.min(from, sum) / most} to={Math.max(from, sum) / most} kind={value >= 0 ? "gain" : "loss"} signed />;
        })}
        <Row name="Left over" hint={MARGINS.phase.hint} value={phase.margin} from={Math.min(0, phase.margin) / most} to={Math.max(0, phase.margin) / most} kind={phase.margin > 0 ? toneOf(MARGINS.phase, phase.margin) : "danger"} />
      </dl>
    </section>
  );
}

interface RowProps {
  name: string;
  hint: string;
  value: number;
  /** Ends of the bar as shares of the largest one. */
  from: number;
  to: number;
  kind: string;
  signed?: boolean;
}

function Row({ name, hint, value, from, to, kind, signed }: RowProps) {
  const text = formatNumber(Math.abs(value), 2);
  return (
    <div className={cx(!signed && styles.phaseSum)}>
      <dt {...tip(hint)}>{name}</dt>
      <dd aria-hidden className={styles.phaseBar}>
        <span data-kind={kind} style={{ "--from": Math.max(0, from), "--to": Math.min(1, Math.max(0, to)) } as CSSProperties} />
      </dd>
      <dd className="num">{`${value < 0 ? "−" : signed ? "+" : ""}${text}°`}</dd>
    </div>
  );
}
