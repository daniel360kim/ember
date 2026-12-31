import { cx } from "@studio/lib/dom";
import { TOOTH } from "../arithmetic";
import styles from "./drawings.module.css";

const TEETH = Array.from({ length: 21 }, (_, i) => i * TOOTH);

/** A servo from the side of its shaft. The horn stands at a right angle to its rod; the dashed ones are a tooth further. */
export function HornView() {
  return (
    <svg viewBox="0 0 320 240" className={styles.drawing} role="img" aria-label="A servo with its horn at a right angle to the rod">
      <rect x={84} y={142} width={128} height={62} rx={4} className={styles.body} />
      <path d="M84 156H66V190H84M212 156H230V190H212" className={styles.body} />
      {[-TOOTH, TOOTH, 0].map((angle) => (
        <g key={angle} className={cx(styles.horn, angle === 0 ? styles.goal : styles.ghost)} transform={`rotate(${angle} 120 173)`}>
          <path d="M108 173L113 60A7 7 0 0 1 127 60L132 173A12 12 0 0 1 108 173Z" />
          {angle === 0 && <circle cx={120} cy={62} r={2.5} className={styles.hole} />}
        </g>
      ))}
      <g transform="translate(120 173)">
        <circle r={8} className={styles.shaft} />
        {TEETH.map((angle) => (
          <path key={angle} d="M0 -8V-10.5" transform={`rotate(${angle})`} className={styles.teeth} />
        ))}
      </g>
      <path d="M120 62H292" className={styles.rod} />
      <path d="M137 62V79H120" className={styles.dimension} />
      <text x={292} y={52} textAnchor="end" className={styles.quiet}>
        Rod to the nozzle
      </text>
      <text x={146} y={86} className={styles.strong}>
        90°
      </text>
      <text x={212} y={112} className={styles.quiet}>
        One tooth is 17°
      </text>
    </svg>
  );
}
