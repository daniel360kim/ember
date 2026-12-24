import type { CSSProperties } from "react";
import { cx } from "../../../lib/dom";
import styles from "../calibrate.module.css";
import type { Estimate } from "../calibration";

interface SpreadTrackProps {
  estimate: Estimate;
  /** What is known to be right, of a simulated flight. */
  truth?: number | null;
  /** The same parameter in other calibrations. */
  others?: readonly { estimate: Estimate; color: string }[];
}

/** The track reaches this many usual spreads to either side of the usual value. */
const REACH = 2.5;

/** An estimate against the usual value, which is in the middle, and the usual spread around it, which is shaded. */
export function SpreadTrack({ estimate, truth = null, others = [] }: SpreadTrackProps) {
  const { unit, usual, spread } = estimate;
  /** 0 to 1 along the track. */
  const place = (value: number): number => {
    const distance = unit === "x" ? Math.log(Math.max(value, 1e-6) / usual) / spread : (value - usual) / spread;
    return Math.min(1, Math.max(0, 0.5 + distance / (2 * REACH)));
  };
  const at = (value: number) => ({ "--at": place(value) }) as CSSProperties;
  const mark = ({ value, interval: [low, high] }: Estimate, color?: string) => (
    <>
      <span className={styles.trackInterval} style={{ "--from": place(low), "--to": place(high), "--mark": color } as CSSProperties} />
      <span className={cx(styles.trackDot, (place(value) === 0 || place(value) === 1) && styles.trackBeyond)} style={{ ...at(value), "--mark": color } as CSSProperties} />
    </>
  );
  return (
    <span className={styles.track} aria-hidden>
      <span className={styles.trackUsual} style={{ "--from": 0.5 - 0.5 / REACH, "--to": 0.5 + 0.5 / REACH } as CSSProperties} />
      <span className={styles.trackMiddle} />
      {others.map(({ estimate: other, color }, i) => (
        <span key={i} className={styles.trackOther} style={{ "--row": i + 1 } as CSSProperties}>
          {mark(other, color)}
        </span>
      ))}
      {mark(estimate)}
      {truth !== null && <span className={styles.trackTruth} style={at(truth)} />}
    </span>
  );
}
