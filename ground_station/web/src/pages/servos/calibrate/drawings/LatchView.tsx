import { cx } from "@studio/lib/dom";
import styles from "./drawings.module.css";

const ARM = "M128 105H202A8 8 0 0 1 202 127L128 131A13 13 0 0 1 128 105Z";
const TURNED = 80;

/** The horn of the parachute servo as a hook: through the loop, or turned away from it. Only the idea, because every latch is another one. */
export function LatchView({ released }: { released: boolean }) {
  return (
    <svg viewBox="0 0 320 240" className={styles.drawing} role="img" aria-label={released ? "The horn has turned away and the loop is free" : "The horn holds the loop"}>
      <rect x={58} y={90} width={94} height={56} rx={4} className={styles.body} />
      {[
        { turn: released ? 0 : TURNED, as: styles.ghost },
        { turn: released ? TURNED : 0, as: styles.goal },
      ].map(({ turn, as }) => (
        <g key={turn} className={cx(styles.horn, as)} transform={`rotate(${turn} 128 118)`}>
          <path d={ARM} />
        </g>
      ))}
      <circle cx={128} cy={118} r={7} className={styles.shaft} />
      <path d={released ? "M190 8C190 34 182 46 178 60A10 10 0 1 0 198 60C194 46 192 34 192 8" : "M186 8V104C176 118 178 140 187 140S198 118 190 104V8"} className={styles.rod} />
      <text x={204} y={22} className={styles.quiet}>
        To the parachute
      </text>
      <text x={312} y={230} textAnchor="end" className={styles.quiet}>
        Your latch may look different
      </text>
    </svg>
  );
}
