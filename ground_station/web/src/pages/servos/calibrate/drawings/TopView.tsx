import { cx } from "@studio/lib/dom";
import styles from "./drawings.module.css";

const TUBE = 84;
const RAD = Math.PI / 180;
/** A point in a direction from body +X towards +Y. Seen from the nose, +Y is up, and y goes down on a screen. */
const at = (angle: number, radius: number): [number, number] => [radius * Math.cos(angle * RAD), -radius * Math.sin(angle * RAD)];

export interface PlaneAt {
  /** deg from +X towards +Y. */
  angle: number;
  as: "goal" | "ghost" | "real";
}

interface TopViewProps {
  /** Planes in which the nozzle tilts. */
  planes?: readonly PlaneAt[];
  /** Directions that the rotation reaches. What it does not reach is marked. */
  reach?: readonly [number, number];
  /** Marks the quarter from +X to +Y. */
  quarter?: boolean;
  label: string;
}

/** The body tube along its axis, seen from the nose like every picture here, with the marks and the plane in which the nozzle tilts. */
export function TopView({ planes = [], reach, quarter = false, label }: TopViewProps) {
  /** A picture of what is there is small, and needs no explanation. */
  const small = Boolean(reach) || planes.every((p) => p.as === "real");
  return (
    <svg viewBox="-160 -120 320 240" className={styles.drawing} data-small={small || undefined} role="img" aria-label={label}>
      <circle r={TUBE} className={styles.round} />
      {reach && <Reach reach={reach} />}
      <path d={`M${-TUBE} 0H${TUBE}M0 ${-TUBE}V${TUBE}`} className={styles.centerline} />
      {planes.map(({ angle, as }, i) => {
        const [x, y] = at(angle, TUBE - 18);
        return (
          <g key={i} className={cx(styles.plane, styles[as])}>
            <path d={`M${-x} ${-y}L${x} ${y}`} />
            <circle cx={x} cy={y} r={11} />
          </g>
        );
      })}
      {quarter && <path d={`M${at(8, 40).join(" ")}A40 40 0 0 0 ${at(82, 40).join(" ")}`} className={styles.dimension} />}
      {quarter && (
        <text x={at(45, 54)[0]} y={at(45, 54)[1]} textAnchor="middle" className={styles.strong}>
          90°
        </text>
      )}
      <path d={`M${TUBE} 0h12M0 ${-TUBE}v-12`} className={styles.marks} />
      <text x={TUBE + 17} y={4}>
        +X
      </text>
      <text x={0} y={-TUBE - 17} textAnchor="middle">
        +Y
      </text>
      {!small && (
        <text x={-152} y={112} className={styles.quiet}>
          Seen from the nose
        </text>
      )}
    </svg>
  );
}

/** Half a turn is every direction, because the nozzle tilts to both sides of the plane. */
function Reach({ reach: [from, to] }: { reach: readonly [number, number] }) {
  const sector = (a: number, b: number) => `M0 0L${at(a, TUBE).join(" ")}A${TUBE} ${TUBE} 0 0 0 ${at(b, TUBE).join(" ")}Z`;
  const gap = 180 - (to - from);
  return gap > 0.5 ? (
    <>
      <path d={sector(to, to + gap)} className={styles.gap} />
      <path d={sector(to + 180, to + 180 + gap)} className={styles.gap} />
    </>
  ) : null;
}
