import { useMemo } from "react";
import { LineChart, useChartSync, type Limit, type LineSeries } from "../../../charts";
import { formatFixed, formatNumber } from "../../../lib/format";
import { SERIES } from "../../../lib/theme";
import type { UnitMeta } from "../../../lib/units";
import type { Playback } from "../../../playback";
import { DataTable, StatusDot, type Column } from "../../../ui";
import styles from "../train.module.css";
import type { Crowd } from "./crowd";
import { bandsOf, historyOf, nozzleAngles, rowsOf, survivors, type RocketRow } from "./spread";

const DEGREES: UnitMeta = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };
const PERCENT: UnitMeta = { unit: "", display_unit: "%", display_scale: 100 };
const TIME = "Since ignition (s)";
const NONE: number[] = [];

/** The same rockets under another policy, next to the one on screen. */
export interface Other {
  /** "first", "best" */
  label: string;
  crowd: Crowd;
}

interface FlightsProps {
  crowd: Crowd;
  playback: Playback;
  selected: number | null;
  onSelect: (rocket: number | null) => void;
  /** Drawn for the rocket that is followed. */
  others: readonly Other[];
}

const CROWD = SERIES[0];
const CHOSEN = SERIES[1];
const OTHERS = [SERIES[2], SERIES[3]];

/** The flights of an evaluation in numbers: how they are spread over time, and one of them among all. */
export function Flights({ crowd, playback, selected, onSelect, others }: FlightsProps) {
  const sync = useChartSync();
  const rows = useMemo(() => rowsOf(crowd), [crowd]);
  const alive = useMemo((): LineSeries[] => {
    const { time, share } = survivors(crowd);
    return [{ id: "share", label: "Not lost", x: time, y: share, unit: PERCENT, color: CROWD }];
  }, [crowd]);
  const angles = useMemo(() => nozzleAngles(crowd), [crowd]);
  const limit = Number(crowd.snapshot.meta.gimbal_limit);
  const limits = useMemo((): Limit[] => (limit > 0 ? [{ y: limit, label: "limit of an axis" }] : []), [limit]);
  const tilt = crowd.snapshot.channels.tilt;
  const chart = { x: NONE, xLabel: TIME, xRange: [0, crowd.duration] as [number, number], sync, playback };
  return (
    <div className={styles.flights}>
      <div className={styles.flightCharts}>
        <LineChart title={crowd.landing ? "Not crashed" : "Not lost"} height="fill" series={alive} yRange={RANGE} {...chart} />
        {tilt && <Spread title="Tilt" crowd={crowd} values={tilt} selected={selected} others={others} chart={chart} />}
        <Spread title="Nozzle angle" crowd={crowd} values={angles} selected={selected} others={NOBODY} limits={limits} chart={chart} />
      </div>
      <div className={styles.rockets}>
        <DataTable label="Rockets" columns={crowd.landing ? LANDING_COLUMNS : COLUMNS} rows={rows} rowKey={(r) => String(r.n)} selected={selected === null ? null : String(selected)} onSelect={(key) => onSelect(Number(key))} rowHeight={26} />
      </div>
    </div>
  );
}

const RANGE: [number, number] = [0, 1];
const NOBODY: Other[] = [];
const NO_LIMITS: Limit[] = [];

interface SpreadProps {
  title: string;
  crowd: Crowd;
  /** [time][rocket], rad */
  values: ArrayLike<number>;
  selected: number | null;
  others: readonly Other[];
  limits?: Limit[];
  chart: Omit<Parameters<typeof LineChart>[0], "title" | "series">;
}

/** The middle nine tenths of those that fly, and the rocket that is followed. */
function Spread({ title, crowd, values, selected, others, limits = NO_LIMITS, chart }: SpreadProps) {
  const series = useMemo((): LineSeries[] => {
    const { time, low, middle, high } = bandsOf(crowd, values);
    const band = (label: string): LineSeries => ({ id: "crowd", label: "Median", x: time, y: middle, unit: DEGREES, color: CROWD, band: { low, high, label } });
    if (selected === null) return [band("5–95 %")];
    // Short names, or the legend would take the room of the curves.
    return [
      band(""),
      ...others.flatMap(({ label, crowd: other }, i): LineSeries[] => {
        const own = other.snapshot.channels.tilt;
        return own ? [{ id: label, label, ...historyOf(other, own, selected), unit: DEGREES, color: OTHERS[i]!, dashed: true }] : [];
      }),
      { id: "chosen", label: "Rocket", ...historyOf(crowd, values, selected), unit: DEGREES, color: CHOSEN },
    ];
  }, [crowd, values, selected, others]);
  return <LineChart title={title} height="fill" series={series} limits={limits} {...chart} />;
}

// --- one row per rocket ----------------------------------------------------------------------------------

const DEG = 180 / Math.PI;
const outcome = (words: [string, string, string]): Column<RocketRow> => ({
  id: "outcome", header: "Outcome", value: (r) => words[r.outcome]!, cell: (r) => <StatusDot tone={r.outcome === 0 ? "danger" : r.outcome === 1 ? "ok" : "warn"}>{words[r.outcome]}</StatusDot>,
});
const NUMBER: Column<RocketRow> = { id: "n", header: "Rocket", numeric: true, width: "66px", value: (r) => r.n };
const TILT: Column<RocketRow> = { id: "tilt", header: "Tilt, °", hint: "The largest one", numeric: true, width: "66px", value: (r) => r.largestTilt, cell: (r) => formatNumber(r.largestTilt * DEG, 2) };
const END: Column<RocketRow> = { id: "end", header: "Until, s", hint: "When it was lost, or its motor had burnt out", numeric: true, width: "72px", value: (r) => r.end, cell: (r) => formatFixed(r.end, 2) };

const COLUMNS: Column<RocketRow>[] = [
  NUMBER, outcome(["Lost", "Held", "Out of time"]),
  { id: "start", header: "From, s", hint: "When it joins: on the pad, or in the middle of the burn", numeric: true, width: "72px", value: (r) => r.start, cell: (r) => (r.start === 0 ? "pad" : formatFixed(r.start, 2)) },
  END, TILT,
];
const LANDING_COLUMNS: Column<RocketRow>[] = [NUMBER, outcome(["Crashed", "Landed", "Out of time"]), { ...END, hint: "When it met the ground" }, TILT];
