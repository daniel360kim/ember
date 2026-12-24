import { useEffect, useMemo } from "react";
import type { JsonSchema } from "../../../api/types";
import { LineChart, useChartSync, type Limit, type LineSeries, type Marker } from "../../../charts";
import { sentence } from "../../../lib/format";
import { PlaybackBar, usePlayback } from "../../../playback";
import type { Flight } from "../../../state/flights";
import { useVehicle } from "../../../state/vehicle";
import { Button, EmptyState, ErrorIcon, SplitPane } from "../../../ui";
import styles from "../control.module.css";
import { canSteer, useLoop, useTrials, type Drawn, type Trial } from "../data";
import { usePage, type Design } from "../page";
import { kickMission, type Kick } from "./kick";
import { KickBar } from "./KickBar";
import { responseOf, type Response } from "./response";
import { ResponseTable } from "./ResponseTable";
import { Rockets } from "./Rockets";

const DEGREES = { unit: "deg" };

/** A quick flight that has been computed. */
export interface Tried {
  drawn: Drawn;
  flight: Flight;
  response: Response;
}

interface TrialViewProps {
  /** Of a mission. */
  schema: JsonSchema;
  drawn: readonly Drawn[];
}

/** The burn of a flight that starts tilted and meets a gust, flown again with every change of a gain. */
export function TrialView({ schema, drawn }: TrialViewProps) {
  const kick = usePage((s) => s.kick);
  const vehicle = useVehicle((s) => s.draft)!;
  const { data: loop, error } = useLoop(drawn[0], null);
  const burn = loop?.burn;
  // The gust waits at the height that a nominal rocket has at that time. Gains make no difference to it.
  const missionFor = useMemo(() => burn && ((design: Design) => kickMission(schema, vehicle, design, kick, burn)), [schema, vehicle, kick, burn?.altitude.at(-1)]);
  const trials = useTrials(drawn, missionFor ?? null);
  const limit = vehicle.stages.flatMap((stage) => stage.motors).find((m) => m.gimbal)?.gimbal?.limit_deg ?? 0;
  const tried = useMemo(() => trials.flatMap(({ drawn: d, flight }): Tried[] => (flight ? [{ drawn: d, flight, response: responseOf(flight, limit, kick.gust > 0 ? kick.gustTime : Infinity) }] : [])), [trials, limit]);
  return (
    <div className={styles.trial}>
      <KickBar kick={kick} flying={trials.some((t) => t.stale)} end={burn?.time.at(-1) ?? null} />
      {tried.length > 0 ? (
        <>
          <Results tried={tried} kick={kick} limit={limit} />
          <ResponseTable trials={trials} tried={tried} kick={kick} limit={limit} />
        </>
      ) : (
        <Nothing trial={trials[0]} error={error} />
      )}
    </div>
  );
}

/** There is no flight to show yet. */
function Nothing({ trial, error }: { trial: Trial | undefined; error: Error | null }) {
  const failure = trial?.error ?? error;
  if (failure) return <EmptyState icon={ErrorIcon} title="The flight could not be computed">{sentence(failure.message)}</EmptyState>;
  if (trial && !canSteer(trial.drawn.design)) return <EmptyState title="No policy yet">Choose the training that the policy comes from.</EmptyState>;
  if (trial?.start) {
    return (
      <EmptyState title="This controller takes its time" actions={<Button onClick={trial.start}>Fly it</Button>}>
        MPPI tries hundreds of plans at every step. One flight takes 10 to 30 seconds, so it is not flown with every change.
      </EmptyState>
    );
  }
  return <EmptyState title="Flying">The first flight of a new design takes up to half a minute, the next ones about a second.</EmptyState>;
}

const UPRIGHT: Limit[] = [{ y: 0, label: "" }];

function Results({ tried, kick, limit }: { tried: readonly Tried[]; kick: Kick; limit: number }) {
  const sync = useChartSync();
  const several = tried.length > 1;
  const playback = usePlayback(0, Math.max(...tried.map(({ flight }) => flight.duration)));
  useEffect(() => {
    playback.setSpeed(0.5);
    playback.setLoop(true);
  }, [playback]);
  const [lean, nozzle] = useMemo(() => {
    const lines = (quantity: "lean" | "nozzle") => tried.map(({ drawn, response }): LineSeries => ({ id: drawn.id, label: several ? drawn.name : quantity, x: response.time, y: response[quantity], unit: DEGREES, color: drawn.color }));
    return [lines("lean"), lines("nozzle")];
  }, [tried, several]);
  const [gust, unnamed] = useMemo((): [Marker[], Marker[]] => (kick.gust > 0 ? [[{ x: kick.gustTime, label: "gust" }], [{ x: kick.gustTime, label: "" }]] : [[], []]), [kick.gust, kick.gustTime]);
  // The stops would only press a small deflection flat.
  const near = Math.max(...tried.map(({ response }) => response.deflection)) > limit / 2;
  const stops = useMemo((): Limit[] => (near ? [{ y: limit, label: "stop" }, { y: -limit, label: "stop" }] : []), [near, limit]);
  const { time } = tried[0]!.response;
  return (
    <>
      <div className={styles.trialBody}>
        <SplitPane id="control.rockets" fixed="second" size={innerWidth < 1180 ? 240 : 340} min={200} max={640}>
          <div className={styles.trialCharts}>
            <LineChart title="Lean downwind" height="fill" x={time} xLabel="Time (s)" series={lean} markers={gust} limits={UPRIGHT} sync={sync} playback={playback} compactLegend={several} />
            <LineChart title="Nozzle" height="fill" x={time} xLabel="Time (s)" series={nozzle} markers={unnamed} limits={stops} sync={sync} playback={playback} compactLegend={several} />
          </div>
          <Rockets tried={tried} playback={playback} wind={kick.gust > 0 || kick.wind > 0} />
        </SplitPane>
      </div>
      <div className={styles.transport}>
        <PlaybackBar playback={playback} />
      </div>
    </>
  );
}
