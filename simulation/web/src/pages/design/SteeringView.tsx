import { useMemo, useState } from "react";
import type { VehicleSpec } from "../../api/specs";
import type { Analysis, Steering } from "../../api/types";
import { LineChart, type LineSeries, type Marker } from "../../charts";
import { formatNumber } from "../../lib/format";
import { SERIES, theme } from "../../lib/theme";
import { useVehicle } from "../../state/vehicle";
import { Button, EmptyState, Field, GimbalIcon, NumberField, Readout, ReadoutRow, StatusDot } from "../../ui";
import styles from "./design.module.css";
import { angleHeld, gainNeeded, gustHeld, verdict, windAngle, windLimit } from "./steering";

const MOMENT = { unit: "N m/°" };
const GAIN = { unit: "°/°" };
const ANGLE = { unit: "deg" };

const AIR = SERIES[0];
const GIMBAL = theme.ember;

interface SteeringViewProps {
  spec: VehicleSpec;
  analysis: Analysis | null;
  /** The motor mount that `onAddGimbal` would put on a gimbal; without one it adds a mount. */
  candidate: string | null;
  onAddGimbal: () => void;
}

/** Whether the gimbal can hold the rocket: its moment against that of the air, over airspeed. */
export function SteeringView({ spec, analysis, candidate, onAddGimbal }: SteeringViewProps) {
  const mount = spec.stages.flatMap((stage) => stage.motors).find((m) => m.gimbal);
  if (!mount?.gimbal) {
    return (
      <EmptyState
        icon={GimbalIcon}
        title="Nothing steers the thrust"
        actions={<Button onClick={onAddGimbal}>{candidate ? `Put ${candidate} on a gimbal` : "Add a motor mount"}</Button>}
      >
        With a gimbal, this view compares the moment it can make with the one of the air, up to the speed the rocket reaches.
      </EmptyState>
    );
  }
  if (!analysis) return <EmptyState title="Working out the moments" />;
  if (!analysis.steering) {
    return (
      <EmptyState icon={GimbalIcon} title="There is no thrust to steer with">
        {analysis.warnings.find((w) => w.includes(`'${mount.name}'`)) ?? `Choose a motor for ${mount.name} first.`}
      </EmptyState>
    );
  }
  return <Authority analysis={analysis} limit={mount.gimbal.limit_deg} />;
}

function Authority({ analysis, limit }: { analysis: Analysis; limit: number }) {
  const steering = analysis.steering!;
  const stale = useVehicle((s) => s.analysing);
  const [wind, setWind] = useState(5);
  const { speed, top_speed: top, balance_speed: balance } = steering;
  const { tone, title, advice } = verdict(steering);
  const needed = useMemo(() => gainNeeded(steering), [steering]);
  // Where the air turns the rocket back by itself, there is nothing to hold.
  const unstable = needed.some((gain) => gain !== 0);

  const series = useMemo((): LineSeries[] => {
    const moments = [
      { id: "aero", label: "Air, per ° of angle of attack", y: steering.aero, unit: MOMENT, color: AIR },
      { id: "gimbal", label: "Gimbal, per ° of deflection", y: steering.gimbal, unit: MOMENT, color: GIMBAL },
    ];
    if (!unstable) return moments;
    return [
      ...moments,
      { id: "gain", label: "Gain needed", y: needed, unit: GAIN, color: AIR },
      { id: "held", label: `Angle of attack held by ${formatNumber(limit)}° of gimbal`, y: angleHeld(steering, limit).map(readable), unit: ANGLE, color: GIMBAL },
      { id: "wind", label: `in ${formatNumber(wind)} m/s of side wind`, y: windAngle(speed, wind).map(readable), unit: ANGLE, color: AIR },
    ];
  }, [steering, limit, wind, speed, needed, unstable]);
  const markers = useMemo((): Marker[] => [
    ...(top !== null ? [{ x: top, label: "burnout" }] : []),
    ...(balance !== null && balance <= speed.at(-1)! ? [{ x: balance, label: "equal" }] : []),
  ], [top, balance, speed]);

  return (
    <div className={styles.steering}>
      <div className={styles.verdict}>
        <StatusDot tone={tone}>
          <strong>{title}</strong>
        </StatusDot>
        {advice && <p>{advice}</p>}
      </div>
      <Figures steering={steering} stale={stale} />
      <div className={styles.authority}>
        <LineChart title="Moment" x={speed} xLabel="Airspeed (m/s)" series={series} markers={markers} readAt={top} height="fill" />
      </div>
      {unstable && (
        <div className={styles.wind}>
          <Field label="Side wind">{(id) => <NumberField id={id} size="sm" value={wind} min={0} max={50} meta={SPEED} onChange={(v) => setWind(v ?? 0)} />}</Field>
          <p className={styles.hint}>
            {windText(wind, windLimit(steering, limit, wind), top)} Moments are about the centre of gravity, with the mass and thrust the rocket has when it first gets that fast.
          </p>
        </div>
      )}
    </div>
  );
}

/** What matters at the end of the burn, when the rocket is fastest. */
function Figures({ steering, stale }: { steering: Steering; stale: boolean }) {
  const { top_speed: top, min_gain: gain, max_incidence_deg: angle, growth_rate: growth } = steering;
  const gust = gustHeld(steering);
  if (top === null) return null;
  return (
    <ReadoutRow className={styles.steeringFigures}>
      <Readout label="Burnout speed" value={formatNumber(top, 3)} unit="m/s" stale={stale} hint="On a straight climb through still air at sea level" />
      {gain !== null && <Readout label="Minimum gain" value={formatNumber(gain, 2)} unit="°/°" stale={stale} hint="Degrees of gimbal per degree of tilt. Below it, the air turns the rocket further than the thrust turns it back." />}
      {angle !== null && <Readout label="Angle held" value={formatNumber(Math.min(angle, 90), 2)} unit="°" stale={stale} hint="Angle of attack that full deflection just balances at burnout" />}
      {gust !== null && <Readout label="Gust held" value={formatNumber(gust, 2)} unit="m/s" stale={stale} hint="Sudden side wind that tilts the flow by that angle at burnout" />}
      {growth !== null && growth > 0 && (
        <Readout label="Tilt doubles" value={formatNumber(Math.LN2 / growth, 2)} unit="s" stale={stale} hint="Time in which a small tilt doubles at burnout without control. The loop with its servos and delays has to be clearly faster." />
      )}
    </ReadoutRow>
  );
}

const SPEED = { unit: "m/s" };

function windText(wind: number, limit: number | null, top: number | null): string {
  if (limit === null) return `The gimbal holds a gust of ${formatNumber(wind)} m/s at every speed shown.`;
  const beyond = top !== null && limit > top ? ", which is faster than this rocket gets" : "";
  return `Above ${formatNumber(limit, 3)} m/s a gust of ${formatNumber(wind)} m/s is more than the gimbal can hold${beyond}.`;
}

/** At low speed every wind makes a steep angle; showing it would flatten what matters. */
const readable = (angle: number | null): number | null => (angle !== null && angle <= 30 ? angle : null);
