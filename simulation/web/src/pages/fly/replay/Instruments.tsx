import { Quaternion, Vector3 } from "three";
import { formatFixed, formatNumber } from "../../../lib/format";
import { usePlaybackState, type Playback } from "../../../playback";
import { poseAt } from "../../../scene";
import type { Flight } from "../../../state/flights";
import styles from "../fly.module.css";
import { readAt, type FlightFacts } from "./facts";

const DEG = 180 / Math.PI;

interface InstrumentProps {
  flight: Flight;
  playback: Playback;
}

/** Wind at the rocket, in words for the arrow next to it. */
export function WindSpeed({ flight, playback }: InstrumentProps) {
  const time = usePlaybackState(playback, (s) => s.time);
  return <span className="num">{formatFixed(Math.hypot(readAt(flight, "wind", time, 0), readAt(flight, "wind", time, 1)), 1)} m/s</span>;
}

/** The numbers of this moment. */
export function Hud({ flight, playback, facts }: InstrumentProps & { facts: FlightFacts }) {
  const time = usePlaybackState(playback, (s) => s.time);
  const read = (name: string) => readAt(flight, name, time);
  return (
    <dl className={styles.hud}>
      <div>
        <dt>{phaseAt(time, flight, facts)}</dt>
        <dd>{formatFixed(time, 2)} s</dd>
      </div>
      <div>
        <dt>Altitude</dt>
        <dd>{formatFixed(read("altitude"), 1)} m</dd>
      </div>
      <div>
        <dt>Speed</dt>
        <dd>{formatFixed(read("speed"), 1)} m/s</dd>
      </div>
      <div>
        <dt>Tilt</dt>
        <dd>{formatFixed(read("tilt") * DEG, 1)}°</dd>
      </div>
      <div>
        <dt>Thrust</dt>
        <dd>{formatFixed(read("thrust"), 1)} N</dd>
      </div>
    </dl>
  );
}

function phaseAt(time: number, flight: Flight, { released, burnout, apogee }: FlightFacts): string {
  const at = (name: string) => flight.events.find((e) => e.name === name)?.time ?? Infinity;
  if (time < at("liftoff")) return "On the pad";
  if (time >= at("landing")) return "Landed";
  if (released !== null && time < released) return "Lifting off";
  if (burnout !== null && time < burnout) return "Under power";
  return apogee !== null && time < apogee ? "Coasting" : "Descending";
}

/** Half the width of the pad in its own units; the limit is at 44. */
const EDGE = 56;
const LIMIT = 44;
/** Seconds of the past that the trail shows. */
const TRAIL = 0.6;
const TRAIL_POINTS = 24;

/**
 * Nozzle and lean in body axes on one scale, seen from the nose, while the motor burns. A controller
 * that works turns the thrust towards where the rocket leans, which in the 3D view is too little to be seen.
 */
export function NozzlePad({ flight, playback, limit, until }: InstrumentProps & { limit: number; until: number }) {
  const time = usePlaybackState(playback, (s) => Math.min(s.time, until + TRAIL));
  if (time >= until + TRAIL) return null;
  const place = (x: number, y: number): [number, number] => {
    const [px, py] = [(LIMIT * x) / limit, (-LIMIT * y) / limit];
    const over = Math.max(Math.abs(px), Math.abs(py)) / (EDGE - 4);
    return over > 1 ? [px / over, py / over] : [px, py];
  };
  const nozzleAt = (t: number) => place(readAt(flight, "gimbal", t, 0), readAt(flight, "gimbal", t, 1));
  const trail = Array.from({ length: TRAIL_POINTS + 1 }, (_, i) => nozzleAt(Math.max(0, time - TRAIL * (1 - i / TRAIL_POINTS))));
  const [nx, ny] = nozzleAt(time);
  const lean = leanAt(flight, time);
  const [lx, ly] = place(lean[0], lean[1]);
  return (
    <figure className={styles.pad}>
      <svg viewBox={`${-EDGE} ${-EDGE} ${2 * EDGE} ${2 * EDGE}`} role="img" aria-label="Nozzle deflection and lean of the rocket">
        <rect x={-LIMIT} y={-LIMIT} width={2 * LIMIT} height={2 * LIMIT} rx={2} className={styles.padLimit} />
        <path d={`M${-LIMIT} 0H${LIMIT}M0 ${-LIMIT}V${LIMIT}`} className={styles.padAxes} />
        <polyline points={trail.map((p) => p.join()).join(" ")} className={styles.padTrail} />
        <circle cx={lx} cy={ly} r={5} className={styles.padLean} />
        <circle cx={nx} cy={ny} r={4} className={styles.padNozzle} />
        <text x={LIMIT - 3} y={LIMIT - 4} textAnchor="end">
          ±{formatNumber(limit * DEG, 2)}°
        </text>
      </svg>
      <figcaption>
        <span data-kind="nozzle">Nozzle</span>
        <span data-kind="lean">Lean</span>
      </figcaption>
    </figure>
  );
}

/** Direction to which the nose leans, in body axes, as long as the tilt in rad. */
function leanAt(flight: Flight, time: number): [number, number] {
  const pose = poseAt(flight, time);
  if (!pose) return [0, 0];
  const up = new Vector3(0, 0, 1).applyQuaternion(new Quaternion(...pose.quaternion).invert());
  const across = Math.hypot(up.x, up.y);
  const tilt = Math.atan2(across, up.z);
  return across > 1e-9 ? [(-up.x / across) * tilt, (-up.y / across) * tilt] : [0, 0];
}
