import { leanOf, NozzlePad, TRAIL } from "../../../domain/NozzlePad";
import { formatFixed } from "../../../lib/format";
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

/** The nozzle and the lean while the motor burns, and for a moment after that. */
export function BurnPad({ flight, playback, limit, round, until }: InstrumentProps & { limit: number; round: boolean; until: number }) {
  const time = usePlaybackState(playback, (s) => Math.min(s.time, until + TRAIL));
  if (time >= until + TRAIL) return null;
  return <NozzlePad time={time} limit={limit} round={round} nozzleAt={(t) => [readAt(flight, "gimbal", t, 0), readAt(flight, "gimbal", t, 1)]} leanAt={(t) => leanOf(poseAt(flight, t)?.quaternion ?? [0, 0, 0, 1])} />;
}
