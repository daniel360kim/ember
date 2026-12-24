import { useCallback, useMemo, useState, type ReactNode } from "react";
import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import type { BatchStatistics, RunInfo, Spread } from "../../../api/types";
import { navigate, useRoute } from "../../../app/router";
import { Histogram, LineChart, type LineSeries, type Marker } from "../../../charts";
import { isSteered } from "../../../domain/controllers";
import { figureOf, MAX_TILT, MEDIAN } from "../../../domain/figures";
import { RunProgress } from "../../../domain/RunProgress";
import { formatNumber, plural, sentence } from "../../../lib/format";
import { SERIES, theme } from "../../../lib/theme";
import { displayUnit, unitLabel } from "../../../lib/units";
import { isActive } from "../../../state/runs";
import { EmptyState, FlyIcon, Notice, Readout, ReadoutRow, Select, StatusDot, type Tone } from "../../../ui";
import { useBatch, useEnsemble } from "../data";
import styles from "../fly.module.css";
import { GENTLE } from "../replay/facts";
import { bandsOf, failuresFirst, numberOf, OUTCOMES, type BatchFlight } from "./batch";
import { FlightTable } from "./FlightTable";
import { Influences } from "./Influences";
import { LandingMap } from "./LandingMap";

interface BatchViewProps {
  info: RunInfo;
  mission: MissionSpec & { vehicle: VehicleSpec };
  head: ReactNode;
}

/** Many flights at once: how often it goes well, where they come down, how much they differ and why. */
export function BatchView({ info, mission, head }: BatchViewProps) {
  const { data, error } = useBatch(info);
  const statistics = data && "count" in data.statistics ? (data.statistics as BatchStatistics) : null;
  const active = isActive(info);
  const waiting = active ? "The first flights are in the air" : info.status === "failed" ? "The flights could not be computed" : "No flight was finished";
  return (
    <div className={styles.run}>
      {head}
      {active && (
        <div className={styles.progress}>
          <RunProgress run={info} />
        </div>
      )}
      {info.error && <Notice tone="danger">{sentence(info.error)}</Notice>}
      {statistics ? (
        <Dashboard run={info.id} statistics={statistics} rows={data!.flights} saved={data!.saved} mission={mission} />
      ) : (
        <EmptyState icon={FlyIcon} title={error ? "The results cannot be shown" : data ? waiting : "Loading the results"}>
          {error && sentence(error.message)}
        </EmptyState>
      )}
    </div>
  );
}

const PATHS = ["position"];

interface DashboardProps {
  run: string;
  statistics: BatchStatistics;
  rows: Parameters<typeof failuresFirst>[0];
  saved: readonly number[];
  mission: BatchViewProps["mission"];
}

function Dashboard({ run, statistics, rows, saved, mission }: DashboardProps) {
  const { query } = useRoute();
  const [selected, select] = useState<number | null>(null);
  const flights = useMemo(() => failuresFirst(rows, saved), [rows, saved]);
  const steered = isSteered(mission.vehicle) && mission.controller.type !== "none";
  const open = useCallback((n: number) => navigate("fly", [run], { flight: String(n), with: query.with }), [run, query.with]);
  const { data: ensemble } = useEnsemble(run, PATHS, saved.length);
  const paths = useMemo(() => (ensemble?.arrays.position ? { flights: ensemble.header.flights, positions: ensemble.arrays.position, instants: ensemble.arrays.time!.length } : null), [ensemble]);
  const { wind } = mission.environment;
  const blowing = wind.model !== "none" && wind.model !== "profile" && wind.speed > 0 ? { speed: wind.speed, from: wind.from_deg } : null;
  return (
    <>
      <Summary statistics={statistics} steered={steered} />
      <div className={styles.dashboard}>
        <div className={`panes ${styles.panels}`}>
          <div className={styles.map}>
            <LandingMap flights={flights} pattern={statistics.landing} paths={paths} wind={blowing} selected={selected} onOpen={open} />
          </div>
          <AltitudeBand statistics={statistics} />
          <TiltBand run={run} saved={saved.length} statistics={statistics} steered={steered} />
          <Distribution flights={flights} statistics={statistics} first="apogee" />
          <Distribution flights={flights} statistics={statistics} first="landing_speed" />
          <FlightTable flights={flights} steered={steered} selected={selected} onSelect={select} onOpen={open} />
          <Influences statistics={statistics} />
        </div>
      </div>
    </>
  );
}

// --- in numbers --------------------------------------------------------------------------------------------

interface CellProps {
  label: string;
  value: string;
  unit: string;
  /** What kind of number it is. */
  delta?: string;
  /** What puts it into perspective, below it. */
  range: string;
  hint: string;
  status?: Tone;
}

function Cell({ range, ...readout }: CellProps) {
  return (
    <div>
      <Readout {...readout} />
      <p className={`num ${styles.range90}`}>{range}</p>
    </div>
  );
}

function Summary({ statistics, steered }: { statistics: BatchStatistics; steered: boolean }) {
  const { landed_rate: safe, landed_interval: [low, high] = [NaN, NaN], outcomes, numbers, count } = statistics;
  const percent = (share: number) => formatNumber(100 * share, share > 0.99 && share < 1 ? 3 : 2);
  const middle = (name: string, label: string, hint = "", status?: Tone) => {
    const spread = numbers[name];
    const { unit, scale } = displayUnit(figureOf(name).meta);
    return spread && <Cell label={label} value={formatNumber(spread.p50 * scale, 3)} unit={unitLabel(unit)} delta="median" range={`${formatNumber(spread.p5 * scale, 3)} to ${formatNumber(spread.p95 * scale, 3)}`} hint={`${hint}${MEDIAN}`} status={status} />;
  };
  return (
    <div className={styles.batchFigures}>
      <ReadoutRow>
        {safe !== undefined && (
          <Cell
            label="Lands safely" value={percent(safe)} unit="%" range={`${percent(low)} to ${percent(high)} %`} status={safe >= 0.95 ? "ok" : safe >= 0.8 ? "warn" : "danger"}
            hint={`Share of ${plural(count, "flight")} that came down under a canopy, or softly on a motor, and never had the nose below the horizon while a motor burned. Given so many flights, the true share lies in the range below with 95 % confidence.`}
          />
        )}
        <div className={styles.outcomes}>
          <h3 className="section">Outcomes</h3>
          <ul>
            {Object.entries(outcomes).map(([outcome, n]) => (
              <li key={outcome}>
                <StatusDot tone={OUTCOMES[outcome as keyof typeof OUTCOMES].tone}>
                  {OUTCOMES[outcome as keyof typeof OUTCOMES].label} <span className="num dim">{n}</span>
                </StatusDot>
              </li>
            ))}
          </ul>
        </div>
        {middle("apogee", "Apogee")}
        {steered && middle("max_tilt", "Max tilt", `${MAX_TILT}. `)}
        {middle("deployment_speed", "Opens at", `Speed when the first recovery device opens. A thin canopy may tear from ${GENTLE} m/s on. `, (numbers.deployment_speed?.p95 ?? 0) > GENTLE ? "warn" : undefined)}
        {middle("landing_speed", "Lands at")}
        {numbers.drift && <Cell label="Field needed" value={formatNumber(numbers.drift.p95, 3)} unit="m" range="around the pad" hint="19 out of 20 flights come down within this distance of the pad." />}
      </ReadoutRow>
    </div>
  );
}

// --- over time -----------------------------------------------------------------------------------------------

const TIME = "Time (s)";
const METRES = { unit: "m" };
const DEGREES = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };

/** The median with the middle nine tenths, and the nominal flight. */
function bandSeries(unit: LineSeries["unit"], { nominal, low, middle, high }: Record<"nominal" | "low" | "middle" | "high", ArrayLike<number | null>>): LineSeries[] {
  return [
    { id: "middle", label: "Median", y: middle, unit, color: SERIES[0], band: { low, high, label: "5–95 %" } },
    { id: "nominal", label: "Nominal", y: nominal, unit, color: theme.text, dashed: true },
  ];
}

function AltitudeBand({ statistics: { altitude, numbers } }: { statistics: BatchStatistics }) {
  const series = useMemo(() => bandSeries(METRES, { nominal: altitude.nominal, low: altitude.p5, middle: altitude.p50, high: altitude.p95 }), [altitude]);
  return <LineChart title="Altitude" height="fill" x={altitude.time as number[]} xLabel={TIME} series={series} readAt={numbers.apogee_time?.p50} />;
}

const TILT = ["tilt"];

/** Up to where most motors still burn, or most rockets still climb. What they do later has nothing to do with holding them upright. */
function TiltBand({ run, saved, statistics, steered }: { run: string; saved: number; statistics: BatchStatistics; steered: boolean }) {
  const end = (steered ? statistics.numbers.burnout_time : statistics.numbers.apogee_time)?.p5;
  const { data, error } = useEnsemble(run, TILT, saved, end);
  const time = data?.arrays.time;
  const tilt = data?.arrays.tilt;
  const bands = useMemo(() => (time && tilt ? bandsOf(tilt, data.header.flights, time.length) : null), [data, time, tilt]);
  const series = useMemo(() => (bands ? bandSeries(DEGREES, bands) : []), [bands]);
  if (error) return <EmptyState title="The tilt cannot be shown">{sentence(error.message)}</EmptyState>;
  return <LineChart title={steered ? "Tilt, burning" : "Tilt, climbing"} height="fill" x={time ?? NONE} xLabel={TIME} series={series} />;
}

const NONE: number[] = [];

// --- distributions ------------------------------------------------------------------------------------------------

/** How one of the headline numbers is distributed. */
function Distribution({ flights, statistics, first }: { flights: readonly BatchFlight[]; statistics: BatchStatistics; first: string }) {
  const [name, setName] = useState(first);
  const { label, meta } = figureOf(name);
  const values = useMemo(() => flights.map((f) => numberOf(f, name)), [flights, name]);
  const spread: Spread | undefined = statistics.numbers[name];
  const nominal = spread?.nominal ?? null;
  const markers = useMemo((): Marker[] => (nominal === null ? [] : [{ x: nominal, label: "nominal" }]), [nominal]);
  const options = Object.keys(statistics.numbers).map((value) => ({ value, label: figureOf(value).label }));
  return (
    <Histogram
      title={label} height="fill" values={values} label={label} unit={meta} markers={markers}
      actions={<Select size="sm" className={styles.quantity} aria-label="Quantity" options={options} value={name} onChange={setName} searchable={false} />}
    />
  );
}
