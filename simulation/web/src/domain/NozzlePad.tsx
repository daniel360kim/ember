import { Quaternion, Vector3 } from "three";
import { formatNumber } from "../lib/format";
import type { Quat } from "../scene";
import styles from "./nozzlepad.module.css";

/** Half the width of the pad in its own units; the limit is at 44. */
const EDGE = 56;
const LIMIT = 44;
/** Seconds of the past that the trail shows. */
export const TRAIL = 0.6;
const TRAIL_POINTS = 24;

interface NozzlePadProps {
  time: number;
  /** Of each axis of the gimbal, or of the tilt of a polar mount, rad. */
  limit: number;
  /** For a polar mount, whose limit is a circle. */
  round?: boolean;
  /** Deflection at a time, rad. */
  nozzleAt: (time: number) => readonly [number, number];
  /** Where the nose leans to, from `leanOf`. */
  leanAt: (time: number) => readonly [number, number];
}

/**
 * Nozzle and lean in body axes on one scale, seen from the nose. A controller that works turns the thrust
 * towards where the rocket leans, which in a 3D view is too little to be seen.
 */
export function NozzlePad({ time, limit, round = false, nozzleAt, leanAt }: NozzlePadProps) {
  const place = ([x, y]: readonly [number, number]): [number, number] => {
    const [px, py] = [(LIMIT * x) / limit, (-LIMIT * y) / limit];
    const over = Math.max(Math.abs(px), Math.abs(py)) / (EDGE - 4);
    return over > 1 ? [px / over, py / over] : [px, py];
  };
  const trail = Array.from({ length: TRAIL_POINTS + 1 }, (_, i) => place(nozzleAt(Math.max(0, time - TRAIL * (1 - i / TRAIL_POINTS)))));
  const [nx, ny] = place(nozzleAt(time));
  const [lx, ly] = place(leanAt(time));
  return (
    <figure className={styles.pad}>
      <svg viewBox={`${-EDGE} ${-EDGE} ${2 * EDGE} ${2 * EDGE}`} role="img" aria-label="Nozzle deflection and lean of the rocket">
        {round ? <circle r={LIMIT} className={styles.limit} /> : <rect x={-LIMIT} y={-LIMIT} width={2 * LIMIT} height={2 * LIMIT} rx={2} className={styles.limit} />}
        <path d={`M${-LIMIT} 0H${LIMIT}M0 ${-LIMIT}V${LIMIT}`} className={styles.axes} />
        <polyline points={trail.map((p) => p.join()).join(" ")} className={styles.trail} />
        <circle cx={lx} cy={ly} r={5} className={styles.lean} />
        <circle cx={nx} cy={ny} r={4} className={styles.nozzle} />
        <text x={LIMIT - 3} y={LIMIT - 4} textAnchor="end">
          ±{formatNumber((limit * 180) / Math.PI, 2)}°
        </text>
      </svg>
      <figcaption>
        <span data-kind="nozzle">Nozzle</span>
        <span data-kind="lean">Lean</span>
      </figcaption>
    </figure>
  );
}

/** Direction to which the nose of a rocket with this attitude leans, in body axes, as long as the tilt in rad. */
export function leanOf(quaternion: Quat): [number, number] {
  const up = new Vector3(0, 0, 1).applyQuaternion(new Quaternion(...quaternion).invert());
  const across = Math.hypot(up.x, up.y);
  const tilt = Math.atan2(across, up.z);
  return across > 1e-9 ? [(-up.x / across) * tilt, (-up.y / across) * tilt] : [0, 0];
}
