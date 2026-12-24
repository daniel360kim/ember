import { useMemo, type ReactNode } from "react";
import type { ChannelInfo } from "../../../api/types";
import { channelSeries, LineChart, useChartSync, type LineSeries, type Marker } from "../../../charts";
import { sentence } from "../../../lib/format";
import { SERIES, theme } from "../../../lib/theme";
import { useChannels } from "../../../state/catalog";
import type { Flight } from "../../../state/flights";
import { Segmented, StatusDot } from "../../../ui";
import styles from "../deploy.module.css";
import { usePage, type Span } from "../page";
import { Lanes } from "./Lanes";
import { StateLog } from "./StateLog";
import { endOf, findingsOf, verdictOf, type Finding } from "./states";

const SPANS: { value: Span; label: string }[] = [
  { value: "climb", label: "Until the parachute" },
  { value: "all", label: "Whole flight" },
];
/** s that are shown after the parachute has opened. */
const AFTER = 1;

interface FlownStatesProps {
  flight: Flight;
  /** Next to the verdict: what flight this is. */
  children?: ReactNode;
}

/** A flight as its flight computer saw it: state by state against what happened, with height and tilt on the same axis. */
export function FlownStates({ flight, children }: FlownStatesProps) {
  const { data: channels } = useChannels();
  const sync = useChartSync();
  const chosen = usePage((s) => s.span);
  const findings = useMemo(() => findingsOf(flight), [flight]);
  const [climb, end] = useMemo(() => [climbOf(flight, findings), endOf(flight)], [flight, findings]);
  const short = climb > 0.9 * end;
  const span = short ? "all" : chosen;
  const range = useMemo((): [number, number] => [0, span === "climb" ? climb : end], [span, climb, end]);
  const choose = (value: Span) => {
    sync.setRange(null);
    usePage.setState({ span: value });
  };
  return (
    <div className={styles.flown}>
      <header className={styles.verdict}>
        <Verdict flight={flight} findings={findings} />
        {children}
      </header>
      <div className={styles.flownBody}>
        <div className={styles.timeline}>
          <div className={styles.timelineHead}>
            <h3 className="section">State by state</h3>
            {!short && <Segmented label="Part of the flight" size="sm" options={SPANS} value={span} onChange={choose} />}
          </div>
          <Lanes flight={flight} findings={findings} range={range} sync={sync} />
          {channels && <Charts flight={flight} channels={channels} findings={findings} range={range} sync={sync} />}
        </div>
        <StateLog flight={flight} findings={findings} />
      </div>
    </div>
  );
}

function Verdict({ flight, findings }: { flight: Flight; findings: readonly Finding[] }) {
  const { tone, title, text } = verdictOf(flight, findings);
  return (
    <div>
      <StatusDot tone={tone}>
        <strong>{title}</strong>
      </StatusDot>
      <p>{sentence(text)}</p>
    </div>
  );
}

/** Until the parachute is open and the top is passed, whichever is later. */
function climbOf(flight: Flight, findings: readonly Finding[]): number {
  const times = flight.events.filter((e) => e.name === "apogee" || e.name === "deploy" || e.name === "release").map((e) => e.time);
  return Math.min(endOf(flight), Math.max(...times, ...findings.slice(0, 3).map((f) => f.noticed ?? 0)) + AFTER);
}

const DEG = Math.PI / 180;
/** Far beyond what steering has to do with, and where a rocket without fins goes as soon as the motor is out. */
const LARGEST_TILT = 30 * DEG;

interface ChartsProps {
  flight: Flight;
  channels: Record<string, ChannelInfo>;
  findings: readonly Finding[];
  range: [number, number];
  sync: ReturnType<typeof useChartSync>;
}

function Charts({ flight, channels, findings, range, sync }: ChartsProps) {
  const [height, tilt] = useMemo((): [LineSeries[], LineSeries[]] => {
    const line = (name: string, label: string, style: Partial<LineSeries>) => channelSeries(flight, channels, name, { label, ...style });
    return [
      [...line("altitude", "true", { color: SERIES[0] }), ...line("nav_altitude", "measured", { color: theme.textDim, dashed: true })],
      line("tilt", "tilt", { color: SERIES[1] }),
    ];
  }, [flight, channels]);
  // The lines of the lanes go on through the charts: what happened, not what was believed.
  const markers = useMemo(() => findings.flatMap(({ happened }): Marker[] => (happened === null ? [] : [{ x: happened, label: "" }])), [findings]);
  // Once it tumbles, the few degrees that matter while it is steered would not show.
  const tumbles = useMemo(() => (flight.component("tilt") ?? []).some((v) => v > LARGEST_TILT), [flight]);
  const [burnout, top] = [findings[1]!.happened, findings[2]!.happened];
  return (
    <>
      <LineChart title="Height" height="fill" x={flight.time} xLabel="Time (s)" series={height} markers={markers} readAt={top} xRange={range} sync={sync} />
      <LineChart title="Tilt" height="fill" x={flight.time} xLabel="Time (s)" series={tilt} markers={markers} readAt={burnout} xRange={range} yRange={tumbles ? CUT : undefined} sync={sync} />
    </>
  );
}

const CUT: [number, number] = [0, LARGEST_TILT];
