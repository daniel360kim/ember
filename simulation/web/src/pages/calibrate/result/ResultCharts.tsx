import { useMemo } from "react";
import { LineChart, useChartSync, type Limit, type LineSeries, type Marker } from "../../../charts";
import { SERIES, theme } from "../../../lib/theme";
import { useFlight } from "../../../state/flights";
import { Segmented, tip } from "../../../ui";
import styles from "../calibrate.module.css";
import { channelName, channelUnit, inOrder, type CalibratedChannel, type Calibration } from "../calibration";
import { usePage, type ChartMode } from "../page";

const NONE: number[] = [];
const MODES = [
  { value: "values", label: "Both" },
  { value: "differences", label: "Difference" },
] as const;

type Values = readonly (number | null)[];

/** Recorded minus simulated, where there is something to compare. */
const minus = (recorded: readonly number[], simulated: Values): (number | null)[] => recorded.map((r, i) => (simulated[i] == null ? null : r - simulated[i]!));

function seriesOf(channel: CalibratedChannel, mode: ChartMode): LineSeries[] {
  const { time: x, recorded, before, after, low, high } = channel;
  const unit = channelUnit(channel);
  const line = (id: string, label: string, y: Values, style: Partial<LineSeries>): LineSeries => ({ id, label, x, y, unit, ...style });
  if (mode === "differences") {
    // That to the vehicle file is much larger and would press this one flat.
    return [
      line("after", "recorded minus calibrated", minus(recorded, after), { color: SERIES[0], band: { low: minus(recorded, high), high: minus(recorded, low), label: "" } }),
    ];
  }
  return [
    line("recorded", "recorded", recorded, { color: theme.text }),
    line("before", "vehicle file", before, { color: theme.textDim, dashed: true }),
    line("after", "calibrated", after, { color: SERIES[0], band: { low, high, label: "" } }),
  ];
}

const ZERO: Limit[] = [{ y: 0, label: "" }];

/** What the instruments have recorded, next to what the simulation says before and after. */
export function ResultCharts({ run, result }: { run: string; result: Calibration }) {
  const sync = useChartSync();
  const mode = usePage((s) => s.mode);
  const { channels, window: [, end], horizon } = result;
  // One channel is enough to get at the events of the calibrated flight.
  const { data: flight } = useFlight(run, 1, ["altitude"]);
  const charts = useMemo(() => inOrder(channels).map((channel) => ({ channel, series: seriesOf(channel, mode) })), [channels, mode]);
  const markers = useMemo((): Marker[] => {
    const at = (name: string) => flight?.events.find((e) => e.name === name)?.time;
    const [liftoff, burnout] = [at("liftoff") ?? 0, at("burnout")];
    return [...(burnout !== undefined && burnout - liftoff < 0.98 * horizon ? [{ x: burnout - liftoff, label: "burnout" }] : []), ...(end < horizon - 0.1 ? [{ x: end, label: "fitted until here" }] : [])];
  }, [flight, end, horizon]);
  const unnamed = useMemo(() => markers.map((m) => ({ ...m, label: "" })), [markers]);
  return (
    <div className={styles.resultCharts}>
      <header>
        <h3 className="section">Log and simulation</h3>
        <Segmented label="What the charts show" size="sm" options={MODES} value={mode} onChange={(next) => usePage.setState({ mode: next })} />
        <span className="dim truncate" {...tip("Nine of ten flights that fit the log lie in it. They have the gusts and the small errors that the log gives away. The calibrated line is without them, so it may leave the band.")}>
          Shaded: possible, with gusts
        </span>
      </header>
      <div className={styles.chartList} style={{ gridTemplateRows: `repeat(${charts.length}, minmax(min-content, 1fr))` }}>
        {charts.map(({ channel, series }, i) => (
          <LineChart
            key={channel.name} title={channelName(channel)} height="fill" x={NONE} xLabel="Time since liftoff (s)" series={series} markers={i === 0 ? markers : unnamed} sync={sync}
            limits={mode === "differences" ? ZERO : undefined} compactLegend={i > 0}
          />
        ))}
      </div>
    </div>
  );
}
