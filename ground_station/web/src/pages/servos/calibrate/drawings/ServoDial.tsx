import styles from "./drawings.module.css";

const RADIUS = 92;
const RAD = Math.PI / 180;
/** 0° is at the left, 90° at the top. */
const at = (angle: number, radius: number): [number, number] => [-radius * Math.cos(angle * RAD), -radius * Math.sin(angle * RAD)];
const arc = (from: number, to: number, radius: number) => `M${at(from, radius).join(" ")}A${radius} ${radius} 0 0 1 ${at(to, radius).join(" ")}`;

interface ServoDialProps {
  low: number;
  high: number;
  center?: number;
  /** Where the servo is told to stand now. */
  now: number | null;
  label: string;
}

/** The whole way of a servo from 0° to 180°, the part of it that it may use, and where it stands. */
export function ServoDial({ low, high, center, now, label }: ServoDialProps) {
  const end = (angle: number, text: string) => {
    const [x, y] = at(angle, RADIUS + 14);
    return (
      <text x={x} y={y + 4} textAnchor={Math.abs(x) < 24 ? "middle" : x < 0 ? "end" : "start"} className={styles.number}>
        {text}
      </text>
    );
  };
  return (
    <svg viewBox="-160 -118 320 138" className={styles.drawing} role="img" aria-label={label}>
      <path d={arc(0, 180, RADIUS)} className={styles.way} />
      <path d={arc(low, high, RADIUS)} className={styles.allowed} />
      {[0, 45, 90, 135, 180].map((angle) => (
        <path key={angle} d={`M${at(angle, RADIUS - 12).join(" ")}L${at(angle, RADIUS - 7).join(" ")}`} className={styles.tick} />
      ))}
      {[low, high].map((angle, i) => (
        <path key={i} d={`M${at(angle, RADIUS - 8).join(" ")}L${at(angle, RADIUS + 8).join(" ")}`} className={styles.end} />
      ))}
      {end(low, `${low.toFixed(1)}°`)}
      {end(high, `${high.toFixed(1)}°`)}
      {center !== undefined && <path d={`M${at(center, RADIUS - 8).join(" ")}L${at(center, RADIUS + 8).join(" ")}`} className={styles.middle} />}
      {now !== null && (
        <g className="live-picture">
          <path d={`M0 0L${at(now, RADIUS - 15).join(" ")}`} className={styles.needle} />
          <circle r={6} className={styles.hub} />
        </g>
      )}
    </svg>
  );
}
