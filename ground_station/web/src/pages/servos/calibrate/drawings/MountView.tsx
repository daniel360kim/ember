import type { MountKind } from "@/api/types";
import styles from "./drawings.module.css";

/** The nozzle in its mount, seen from the nose, with what each servo does to it, by its plug if `names` is set. */
export function MountView({ kind, names = false }: { kind: MountKind; names?: boolean }) {
  return (
    <svg viewBox="-60 -46 120 92" className={styles.drawing} aria-hidden>
      <circle r={40} className={styles.round} />
      {kind === "xy" ? (
        <path d="M-32 0H32M-27 -4L-32 0L-27 4M27 -4L32 0L27 4M0 -32V32M-4 -27L0 -32L4 -27M-4 27L0 32L4 27" className={styles.arrow} />
      ) : (
        <>
          <g transform="rotate(-30)">
            <path d="M-26 0H26M-21 -4L-26 0L-21 4M21 -4L26 0L21 4" className={styles.arrow} />
          </g>
          <path d="M33 -5A33 33 0 0 0 9 -32M15 -35L9 -32L13 -26" className={styles.turnArrow} />
        </>
      )}
      <circle r={9} className={styles.nozzleEnd} />
      {names && (
        <g className={styles.small}>
          <text x={kind === "xy" ? 24 : 14} y={kind === "xy" ? 10 : 15}>
            {kind === "xy" ? "J6" : "J7"}
          </text>
          <text x={kind === "xy" ? 6 : 33} y={kind === "xy" ? -22 : -29}>
            {kind === "xy" ? "J7" : "J6"}
          </text>
        </g>
      )}
    </svg>
  );
}
