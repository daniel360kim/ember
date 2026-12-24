import { useMemo, useState, type ReactNode } from "react";
import type { RunInfo } from "../../../api/types";
import { LineChart, type LineSeries } from "../../../charts";
import { formatFixed, formatNumber, NO_VALUE, sentence } from "../../../lib/format";
import { SERIES, theme } from "../../../lib/theme";
import { usePlaybackState, type Playback } from "../../../playback";
import { ColorBar } from "../../../scene";
import { EmptyState, ErrorIcon, Segmented, tip } from "../../../ui";
import { usePolicy, type Checkpoint, type Evaluation, type Policy, type Training } from "../data";
import type { Crowd } from "../gym/crowd";
import { NetworkFacts } from "../NetworkFacts";
import styles from "../train.module.css";
import { Checkpoints } from "./Checkpoints";
import { followsTheBurn, gainsOf, lawAt, pidLaw, readLaw, remarksOn, statesOf, type Side } from "./law";
import { LawMap, type Place } from "./LawMap";

interface PolicyViewProps {
  /** Whether all evaluations until now are known. */
  loaded: boolean;
  run: RunInfo;
  training: Training;
  /** The evaluation each checkpoint comes from. */
  evaluations: Record<Checkpoint, Evaluation | null>;
  /** The flights on screen and their clock. */
  crowd: Crowd | null;
  playback: Playback;
}

/** What a trained policy does, what it takes, and what can be done with it. */
export function PolicyView({ loaded, run, training, evaluations, crowd, playback }: PolicyViewProps) {
  const [checkpoint, choose] = useState<Checkpoint>("best.pt");
  const missing = loaded && !evaluations[checkpoint];
  const { data, error } = usePolicy(run.id, checkpoint, evaluations[checkpoint]?.iteration ?? null);
  return (
    <div className={styles.policy}>
      <Checkpoints run={run} training={training} evaluations={evaluations} chosen={checkpoint} onChoose={choose} />
      {data ? (
        <>
          {training.task.type === "ascent" && <ControlLaw policy={data} crowd={crowd} playback={playback} />}
          <Part title="Network">
            <NetworkFacts check={data.header} network={training.policy} />
          </Part>
        </>
      ) : (
        <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "The policy could not be read" : missing ? "There is no policy yet" : "Reading the policy"}>
          {error ? sentence(error.message) : missing && "The first one is saved after the first evaluation."}
        </EmptyState>
      )}
    </div>
  );
}

function Part({ title, actions, children }: { title: string; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className={styles.part}>
      <header>
        <h3 className="section">{title}</h3>
        {actions}
      </header>
      {children}
    </section>
  );
}

const SIDES = [
  { value: 0, label: "Towards x", hint: "Tilts towards the x axis of the rocket" },
  { value: 1, label: "Towards y", hint: "Tilts towards the y axis of the rocket" },
] as const;

const DEG = 180 / Math.PI;
const DEGREES = { unit: "rad", display_unit: "deg", display_scale: DEG };

function ControlLaw({ policy, crowd, playback }: { policy: Policy; crowd: Crowd | null; playback: Playback }) {
  const [side, setSide] = useState<Side>(0);
  const [pointed, point] = useState<Place | null>(null);
  const limit = policy.header.gimbal_limit;
  const varies = useMemo(() => followsTheBurn(policy), [policy]);
  // Only a law that changes has to follow the clock, and it does not have to do so with every frame.
  const time = usePlaybackState(playback, (s) => (varies ? Math.round(s.time * 20) / 20 : 0));
  const law = useMemo(() => lawAt(policy, side, time), [policy, side, time]);
  const pid = useMemo(() => pidLaw(policy), [policy]);
  const dots = useMemo(() => (crowd ? { read: () => statesOf(crowd, side, playback.time), onChange: (listener: () => void) => playback.onTime(listener) } : undefined), [crowd, side, playback]);
  const scale = useMemo(() => ({ map: "diverging" as const, min: -limit, max: limit }), [limit]);
  const angle = (of: typeof law) => `${formatFixed(readLaw(of, pointed!.tilt, pointed!.rate) * DEG, 1)}°`;
  const remarks = useMemo(() => remarksOn(policy), [policy]);
  return (
    <Part title="Where it turns the nozzle" actions={<Segmented label="Side of the rocket" size="sm" options={SIDES} value={side} onChange={setSide} />}>
      <div className={styles.laws}>
        <LawMap title={varies ? <>Policy <span className="num dim">at {formatFixed(time, 1)} s</span></> : "Policy"} law={law} limit={limit} against={pid} dots={dots} pointed={pointed} onPoint={point} />
        <LawMap title="PID of the flight computer" law={pid} limit={limit} pointed={pointed} onPoint={point} />
      </div>
      <div className={styles.lawLegend}>
        <ColorBar flat scale={scale} label="" unit={DEGREES} />
        <p className={styles.note}>
          {pointed ? (
            <>
              Tilt <span className="num">{formatFixed(pointed.tilt * DEG, 1)}°</span>, turning at <span className="num">{formatFixed(pointed.rate * DEG, 0)}°/s</span>: policy <span className="num">{angle(law)}</span>, PID <span className="num">{angle(pid)}</span>
            </>
          ) : (
            <>Colours: nozzle angle that pushes a lean back. White line: the nozzle stays centred, dashed for the PID.{dots && " Dots: the rockets on the left, right now."}</>
          )}
        </p>
      </div>
      <Slopes policy={policy} varies={varies} time={time} />
      {remarks.map((remark) => (
        <p key={remark} className={styles.remark}>{remark}</p>
      ))}
    </Part>
  );
}

/** The gains of the PID that the policy is like while the rocket is nearly upright. */
function Slopes({ policy, varies, time }: { policy: Policy; varies: boolean; time: number }) {
  const [x, y] = [gainsOf(policy, 0), gainsOf(policy, 1)];
  const moments = Array.from(policy.arrays.time!);
  const now = moments.reduce((best, t, i) => (Math.abs(t - time) < Math.abs(moments[best]! - time) ? i : best), 0);
  const [kp, kd] = policy.header.pid_gains;
  const rows = [
    { name: "Policy, towards x", ...x[varies ? now : 2]! },
    { name: "Policy, towards y", ...y[varies ? now : 2]! },
    { name: "PID", kp, kd, centre: 0 },
  ];
  const series = useMemo(
    (): LineSeries[] => [
      { id: "x", label: "x", x: moments, y: x.map((g) => g.kp), color: SERIES[0] },
      { id: "y", label: "y", x: moments, y: y.map((g) => g.kp), color: SERIES[1] },
      { id: "pid", label: "PID", x: moments, y: moments.map(() => kp), color: theme.textDim, dashed: true },
    ],
    [policy],
  );
  return (
    <>
      <table className={styles.slopes}>
        <caption>Near upright it is most like a PID with</caption>
        <thead>
          <tr>
            <th />
            <th scope="col">Kp</th>
            <th scope="col">Kd</th>
            <th scope="col" {...tip("Tilt at which it leaves the nozzle centred. The rocket ends up near it")}>Centred at</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.name}>
              <th scope="row">{row.name}</th>
              <td className="num">{formatNumber(row.kp, 2)}</td>
              <td className="num">
                {formatNumber(row.kd, 2)} <span className="dim">s</span>
              </td>
              <td className="num">{row.centre === null ? NO_VALUE : `${formatFixed(row.centre * DEG, 1)}°`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {varies && <LineChart title="Kp over the burn" height={140} x={NONE} xLabel="Since ignition (s)" series={series} yRange={FROM_ZERO} />}
    </>
  );
}

const NONE: number[] = [];
const FROM_ZERO: [number, null] = [0, null];
