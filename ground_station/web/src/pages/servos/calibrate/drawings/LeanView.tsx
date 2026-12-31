import { cx } from "@studio/lib/dom";
import styles from "./drawings.module.css";

const LEAN = 11;
const TURNED = 24;

/** Two rockets leaned to the right: with a nozzle that steers right, and with one that steers wrong. */
export function LeanView() {
  return (
    <svg viewBox="0 0 320 240" className={styles.drawing} role="img" aria-label="Right: the nozzle moves away from the side the rocket leans to. Wrong: it moves to the same side.">
      <Leaned x={78} good />
      <Leaned x={236} good={false} />
      <path d="M160 16V224" className={styles.divide} />
    </svg>
  );
}

function Leaned({ x, good }: { x: number; good: boolean }) {
  // On the screen a positive turn is clockwise: the nose goes to the right and the end of the nozzle to the left.
  return (
    <g transform={`translate(${x} 0)`}>
      <path d="M0 26V196" className={styles.centerline} />
      <g transform={`rotate(${LEAN} 0 118)`}>
        <path d="M-13 62C-13 44 -6 32 0 26C6 32 13 44 13 62V164H-13Z" className={styles.rocket} />
        <g transform={`rotate(${good ? TURNED : -TURNED} 0 160)`} className={cx(styles.nozzle, good ? styles.goal : styles.wrong)}>
          <path d="M-6 164H6L10 186H-10Z" />
          <path d="M0 190V214" className={styles.jet} />
        </g>
      </g>
      <path d="M34 34h22m-6 -5l6 5l-6 5" className={styles.arrow} />
      <text x={34} y={24} className={styles.quiet}>
        leans
      </text>
      <text x={0} y={234} textAnchor="middle" className={good ? styles.good : styles.bad}>
        {good ? "✓ Away" : "✕ Same way"}
      </text>
    </g>
  );
}
