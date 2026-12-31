import type { MountKind } from "@/api/types";
import styles from "./mount.module.css";

/** Outline of the body tube, and how far the nozzle may go, in units of the drawing. */
const TUBE = 62;
const LIMIT = 25;

/** Double arrow along x, centered. */
const ARROW = "M-34 0H34M-28 -5L-34 0L-28 5M28 -5L34 0L28 5";

/** What the two servos do in a mount, seen from the nose with +X right and +Y up, like the pad. */
export function MountDrawing({ kind, size = 132 }: { kind: MountKind; size?: number }) {
  return (
    <svg
      className={styles.drawing} viewBox="-76 -76 152 152" width={size} height={size} role="img"
      aria-label={kind === "xy" ? "J6 moves the nozzle sideways, J7 up and down" : "J6 turns the plane, J7 moves the nozzle along it"}
    >
      <circle r={TUBE} className={styles.tube} />
      {kind === "xy" ? (
        <>
          <rect x={-LIMIT} y={-LIMIT} width={2 * LIMIT} height={2 * LIMIT} rx={2} className={styles.limit} />
          <path d={ARROW} className={styles.first} />
          <path d={ARROW} transform="rotate(90)" className={styles.second} />
          <circle r={9} className={styles.nozzle} />
          <text x={47} y={4} className={styles.firstText}>
            J6
          </text>
          <text x={0} y={-43} className={styles.secondText}>
            J7
          </text>
        </>
      ) : (
        <>
          <circle r={LIMIT} className={styles.limit} />
          {/* The plane, which turns, and the arrow for its turning. */}
          <path d={`M${-TUBE + 10} 0H${TUBE - 10}`} transform="rotate(-32)" className={styles.plane} />
          <path d="M51 -8A51.6 51.6 0 0 0 18 -48.4M22.5 -54L18 -48.4L24 -44M45.7 -13.4L51 -8L54 -15" className={styles.first} />
          <g transform="rotate(-32)">
            <path d={ARROW} className={styles.second} />
            <circle r={9} className={styles.nozzle} />
          </g>
          <text x={36} y={-41} className={styles.firstText} dx={11} dy={-9}>
            J6
          </text>
          <text x={-40} y={42} className={styles.secondText}>
            J7
          </text>
        </>
      )}
    </svg>
  );
}
