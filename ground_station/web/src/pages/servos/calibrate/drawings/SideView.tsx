import type { ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import styles from "./drawings.module.css";

/** Where the nozzle is hung up, and how far its end is from there, in the units of the picture. */
const PIVOT = { x: 160, y: 66 };
export const LENGTH = 128;
const TUBE = 42; // half the width of the body tube
const EDGE = 108; // its lower end

const RAD = Math.PI / 180;
/** The end of the nozzle at an angle, to the right for a positive one. */
const endAt = (angle: number, length = LENGTH): [number, number] => [PIVOT.x + length * Math.sin(angle * RAD), PIVOT.y + length * Math.cos(angle * RAD)];

export interface NozzleAt {
  angle: number;
  /** "goal": as it has to be. "ghost": another place it can be in. "real": where that of the simulated board is. */
  as: "goal" | "ghost" | "real";
}

interface SideViewProps {
  nozzles: readonly NozzleAt[];
  /** Name of the side to the right: "+X". */
  right?: string;
  /** What is measured. */
  measure?: "gauge" | "ruler";
  /** Marks where the nozzle would touch the body tube. */
  clearance?: boolean;
  label: string;
}

/** The tail of the rocket from the side, cut open: the body tube, and the motor with its nozzle in it. */
export function SideView({ nozzles, right, measure, clearance = false, label }: SideViewProps) {
  /** A picture of what is there is small, and needs no explanation. */
  const seen = nozzles.every((n) => n.as === "real");
  const ends = nozzles.filter((n) => n.as === "ghost").map((n) => n.angle);
  const [least, most] = [Math.min(...ends), Math.max(...ends)];
  return (
    <svg viewBox="0 0 320 240" className={styles.drawing} data-small={seen || undefined} role="img" aria-label={label}>
      <path d={`M${PIVOT.x} 6V228`} className={styles.centerline} />
      {nozzles.map(({ angle, as }, i) => (
        <g key={i} className={cx(styles.nozzle, styles[as])} transform={`rotate(${-angle} ${PIVOT.x} ${PIVOT.y})`}>
          <path d={`M${PIVOT.x - 22} 18H${PIVOT.x + 22}V158L${PIVOT.x + 32} ${PIVOT.y + LENGTH}H${PIVOT.x - 32}L${PIVOT.x - 22} 158Z`} />
          <path d={`M${PIVOT.x} 18V${PIVOT.y + LENGTH + 22}`} className={styles.ownLine} />
        </g>
      ))}
      <path d={`M${PIVOT.x - TUBE} 8V${EDGE}M${PIVOT.x + TUBE} 8V${EDGE}`} className={styles.tube} />
      <circle cx={PIVOT.x} cy={PIVOT.y} r={4} className={styles.pivot} />
      {clearance && [-1, 1].map((side) => <circle key={side} cx={PIVOT.x + side * (TUBE - 8)} cy={EDGE - 4} r={14} className={styles.careful} />)}
      {measure && ends.length > 1 && (measure === "gauge" ? <Gauge least={least} most={most} /> : <Ruler least={least} most={most} />)}
      {right && (
        <>
          <text x={312} y={40} textAnchor="end">
            {right}
          </text>
          <text x={8} y={40}>{right.replace("+", "−")}</text>
        </>
      )}
      {!seen && (
        <text x={PIVOT.x + TUBE + 8} y={20} className={styles.quiet}>
          Body tube
        </text>
      )}
    </svg>
  );
}

/** A phone with an angle gauge, held to the nozzle, and the angles to both sides. */
function Gauge({ least, most }: { least: number; most: number }) {
  const radius = LENGTH + 20;
  const arc = (from: number, to: number) => {
    const [a, b] = [endAt(from, radius), endAt(to, radius)];
    return `M${a[0]} ${a[1]}A${radius} ${radius} 0 0 ${to > from ? 0 : 1} ${b[0]} ${b[1]}`;
  };
  const at = (angle: number, text: string): ReactNode => {
    const [x, y] = endAt(angle * 1.4, radius + 16);
    return (
      <text x={x} y={y} textAnchor="middle" className={styles.strong}>
        {text}
      </text>
    );
  };
  return (
    <g>
      <path d={arc(0, least)} className={styles.dimension} />
      <path d={arc(0, most)} className={styles.dimension} />
      {at(least, "2")}
      {at(most, "1")}
      <g transform={`rotate(${-most} ${PIVOT.x} ${PIVOT.y})`}>
        <rect x={PIVOT.x + 23} y={PIVOT.y + 47} width={12} height={44} rx={3} className={styles.phone} />
      </g>
      <text x={PIVOT.x + TUBE + 24} y={PIVOT.y + 72} className={styles.quiet}>
        Phone
      </text>
      <text x={PIVOT.x + TUBE + 24} y={PIVOT.y + 86} className={styles.quiet}>
        along it
      </text>
    </g>
  );
}

/** The distance between the two places of the end, and how far that is from the pivot. */
function Ruler({ least, most }: { least: number; most: number }) {
  const [a, b] = [endAt(least), endAt(most)];
  const y = 226;
  const x = 62;
  return (
    <g>
      <path d={`M${a[0]} ${a[1]}V${y + 5}M${b[0]} ${b[1]}V${y + 5}M${a[0]} ${y}H${b[0]}`} className={styles.dimension} />
      <circle cx={a[0]} cy={a[1]} r={3} className={styles.point} />
      <circle cx={b[0]} cy={b[1]} r={3} className={styles.point} />
      <text x={b[0] + 10} y={y + 4} className={styles.strong}>
        Distance
      </text>
      <path d={`M${PIVOT.x - 8} ${PIVOT.y}H${x - 5}M${a[0] - 8} ${a[1]}H${x - 5}M${x} ${PIVOT.y}V${a[1]}`} className={styles.dimension} />
      <text x={x - 8} y={(PIVOT.y + a[1]) / 2 + 4} textAnchor="end" className={styles.strong}>
        Length
      </text>
    </g>
  );
}
