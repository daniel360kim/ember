import { useEffect, useMemo } from "react";
import type { AeroResult, AeroSample, Analysis } from "../../api/types";
import type { VehicleSpec } from "../../api/specs";
import { LineChart, useChartSync, type ChartSync, type LineSeries } from "../../charts";
import { useLatest } from "../../lib/dom";
import { formatNumber, formatQuantity } from "../../lib/format";
import type { UnitMeta } from "../../lib/units";
import { usePlayback, type Playback } from "../../playback";
import type { Query } from "../../state/query";
import { useVehicle } from "../../state/vehicle";
import { Button, ChevronDownIcon, EmptyState, Field, IconButton, Menu, Notice, NumberField, Readout, ReadoutRow, Select } from "../../ui";
import styles from "./aero.module.css";
import { ALPHA_ENDS, DEG, distinct, MACH_ENDS, readCurve, snap, sweep, topMach, type Source } from "./curves";
import { useCoefficients, useLasting, useSettled, withoutDatabase, type SweepRequest } from "./data";
import { setPage, usePage } from "./page";
import { angleCharts, machCharts, readingPoint, type Curves, type ReadingPoint } from "./readings";

const METRES: UnitMeta = { unit: "m" };
const DEGREES: UnitMeta = { unit: "deg" };

/** Coefficients of the vehicle against Mach number and angle of attack, with samples from flow solvers on top. */
export function CoefficientsView({ sources }: { sources: readonly Source[] }) {
  const spec = useVehicle((s) => s.draft);
  const analysis = useVehicle((s) => s.analysis);
  const problem = useVehicle((s) => s.analysisError);
  if (!spec) return null;
  if (!analysis) return <EmptyState title={problem ? "The vehicle could not be analysed" : "Analysing the vehicle"}>{problem}</EmptyState>;
  return <Coefficients spec={spec} analysis={analysis} sources={sources} />;
}

/** The sweeps behind the charts. The last ones stay while new ones are computed. */
function useSweeps(spec: VehicleSpec, analysis: Analysis, at: ReadingPoint, altitude: number, samples: readonly AeroSample[]) {
  const owner = useVehicle((s) => s.id) ?? "";
  const machs = distinct(samples.map((s) => s.mach), 4).join();
  const angles = distinct(samples.map((s) => s.alpha * DEG), 4).join();
  const corrected = analysis.aero_database !== null && analysis.aero_database.problem === null;
  const { mach, alphaDeg, machEnd, alphaEnd } = at;
  const wanted = useMemo(() => {
    const numbers = (list: string) => (list ? list.split(",").map(Number) : []);
    // Every curve has a point where it is read, so that the same number stands everywhere.
    const alongMach: SweepRequest = { spec, altitude, machs: sweep(0.01, machEnd, 81, [mach, ...numbers(machs)]), alphasDeg: [alphaDeg] };
    const alongAngle: SweepRequest = { spec, altitude, machs: [mach], alphasDeg: sweep(0, alphaEnd, 73, [alphaDeg, ...numbers(angles)]) };
    return { alongMach, alongAngle, corrected };
  }, [spec, altitude, mach, alphaDeg, machEnd, alphaEnd, machs, angles, corrected]);
  const settled = useSettled(wanted);

  const { alongMach, alongAngle } = settled;
  const alone = (request: SweepRequest) => (settled.corrected ? { ...request, spec: withoutDatabase(request.spec) } : null);
  const queries = [
    useLasting(useCoefficients(alongMach), owner),
    useLasting(useCoefficients({ ...alongMach, powerOn: true }), owner),
    useLasting(useCoefficients(alongAngle), owner),
    useLasting(useCoefficients(alone(alongMach)), owner),
    useLasting(useCoefficients(alone(alongAngle)), owner),
  ] as const;
  const [byMach, burning, byAngle, machAlone, angleAlone] = queries;
  const pair = (model: Query<AeroResult>, builtIn: Query<AeroResult>): Curves | null => (model.data ? { model: model.data, builtIn: settled.corrected ? builtIn.data : null } : null);
  return {
    byMach: useMemo(() => pair(byMach, machAlone), [byMach.data, machAlone.data, settled.corrected]),
    byAngle: useMemo(() => pair(byAngle, angleAlone), [byAngle.data, angleAlone.data, settled.corrected]),
    burning: burning.data,
    stale: settled !== wanted || queries.some((q) => q.loading),
    error: queries.find((q) => q.error)?.error ?? null,
    retry: () => queries.filter((q) => q.error).forEach((q) => q.reload()),
  };
}

function Coefficients({ spec, analysis, sources }: { spec: VehicleSpec; analysis: Analysis; sources: readonly Source[] }) {
  const chosen = usePage();
  const invalid = useVehicle((s) => s.errors.length > 0);
  const samples = useMemo(() => sources.flatMap((s) => s.samples), [sources]);
  const at = readingPoint(chosen, topMach(analysis), samples);
  const { byMach, byAngle, burning, stale, error, retry } = useSweeps(spec, analysis, at, chosen.altitude, samples);
  const { cg } = analysis;
  // What the curves were computed for, not what is being typed.
  const shownAngle = byMach?.model.alpha_deg[0] ?? 0;
  const shownMach = byAngle?.model.mach[0] ?? 0;
  const left = useMemo(() => byMach && machCharts(byMach, burning, cg, shownAngle, sources), [byMach, burning, cg.loaded, cg.empty, shownAngle, sources]);
  const right = useMemo(() => byAngle && angleCharts(byAngle, cg, shownMach, sources), [byAngle, cg.loaded, cg.empty, shownMach, sources]);

  const setMach = (mach: number) => setPage({ mach });
  const setAngle = (alphaDeg: number) => setPage({ alphaDeg });
  const sampledMachs = distinct(samples.map((s) => s.mach), 3);
  const sampledAngles = distinct(samples.map((s) => s.alpha * DEG), 2);
  const machCursor = useCursor(at.mach, at.machEnd, (x) => setMach(snap(x, 0.01, sampledMachs, at.machEnd)));
  const angleCursor = useCursor(at.alphaDeg, at.alphaEnd, (x) => setAngle(snap(x, 1, sampledAngles, at.alphaEnd)));
  const [machSync, angleSync] = [useChartSync(), useChartSync()];
  const range = useMemo((): [number, number] => [0, analysis.length], [analysis.length]);

  if (!left || !right) {
    return (
      <EmptyState title={error ? "The coefficients could not be computed" : "Computing coefficients"} actions={error && <Button onClick={retry}>Try again</Button>}>
        {error?.message}
      </EmptyState>
    );
  }
  return (
    <div className={styles.coefficients}>
      {(invalid || error) && <Notice tone="danger">{invalid ? "The design is not valid. The curves are those of its last valid version." : error!.message}</Notice>}
      <div className={styles.reading}>
        <Field label="Altitude" className={styles.altitude}>
          {(id) => <NumberField id={id} size="sm" value={chosen.altitude} meta={METRES} min={0} max={30_000} onChange={(altitude) => altitude !== null && setPage({ altitude })} />}
        </Field>
        <Figures at={at} curves={byMach!} burning={burning} analysis={analysis} stale={stale} />
      </div>
      <div className={styles.scroll}>
        <div className={`panes ${styles.axes}`}>
          <header>
            <h2 className="section">Against Mach number</h2>
            <Position label="at" unit={DEGREES} value={at.alphaDeg} max={180} onChange={setAngle} samples={sampledAngles} name="Angle of attack" />
            <AxisEnd label="End of the Mach axis" choices={MACH_ENDS} value={at.machEnd} least={at.mach} onChange={(machEnd) => setPage({ machEnd })} />
          </header>
          <header>
            <h2 className="section">Against angle of attack</h2>
            <Position label="at Mach" value={at.mach} max={5} onChange={setMach} samples={sampledMachs} name="Mach number" />
            <AxisEnd label="End of the angle axis" unit="°" choices={ALPHA_ENDS} value={at.alphaEnd} least={at.alphaDeg} onChange={(alphaEnd) => setPage({ alphaEnd })} />
          </header>
        </div>
        <Charts
          range={range}
          columns={[
            { xLabel: "Mach number", cursor: machCursor, sync: machSync, charts: [left.force, left.slope, left.centre] },
            { xLabel: "Angle of attack (°)", cursor: angleCursor, sync: angleSync, charts: [right.force, right.normal, right.centre] },
          ]}
        />
      </div>
    </div>
  );
}

// --- the condition ---------------------------------------------------------------------------------

/** A position on the x axis that charts show as a line and move on a click. To them it is a playback that stands still. */
function useCursor(value: number, end: number, onMove: (x: number) => void): Playback {
  const cursor = usePlayback(0, Math.max(end, value));
  const latest = useLatest({ value, onMove });
  useEffect(() => cursor.seek(value), [cursor, value, end]);
  useEffect(() => cursor.onTime((x) => Math.abs(x - latest.current.value) > 1e-9 && latest.current.onMove(x)), [cursor, latest]);
  return cursor;
}

/** The main numbers at the chosen Mach number and angle, and what a database changes about them. */
function Figures({ at, curves, burning, analysis, stale }: { at: ReadingPoint; curves: Curves; burning: AeroResult | null; analysis: Analysis; stale: boolean }) {
  const read = (result: AeroResult | null, name: "ca" | "cn_alpha" | "cp") => result && readCurve(result.mach, result.series[name].map((row) => row[0] ?? null), at.mach);
  const { model, builtIn } = curves;
  const { cg, diameter } = analysis;
  const cp = read(model, "cp");
  const cpAlone = read(builtIn, "cp");
  const margin = (station: number, balance: number) => (balance - station) / diameter;
  const change = (now: number | null, before: number | null, text: (v: number) => string) =>
    now === null || before === null || Math.abs(now - before) < 1e-3 * Math.abs(before) ? undefined : `${now > before ? "+" : "−"}${text(Math.abs(now - before))}`;
  const coefficient = (name: "ca" | "cn_alpha", digits: number) => ({ value: formatNumber(read(model, name), digits), delta: change(read(model, name), read(builtIn, name), (v) => formatNumber(v, 2)) });
  return (
    <ReadoutRow className={styles.figures}>
      <Readout label="Airspeed" value={formatNumber(at.mach * model.air.sound_speed, 3)} unit="m/s" stale={stale} hint={`Mach ${formatNumber(at.mach)} in the standard atmosphere at this altitude`} />
      <Readout label="Axial force" {...coefficient("ca", 3)} stale={stale} hint={`Coefficient on the largest cross-section; at zero angle the same as drag. ${formatNumber(read(burning, "ca"), 3)} while the motor burns and fills part of the base.`} />
      <Readout label="Normal force" {...coefficient("cn_alpha", 3)} unit="/rad" stale={stale} hint="Normal force coefficient over the angle of attack" />
      <Readout label="CP from tail" value={formatNumber(cp === null ? null : cp * 1000, 4)} unit="mm" delta={change(cp, cpAlone, (v) => formatNumber(v * 1000, 2))} stale={stale} hint="Centre of pressure: where the normal force acts" />
      <Readout
        label="Static margin"
        value={cp === null ? "—" : formatNumber(margin(cp, cg.loaded), 3)}
        unit="cal"
        delta={cp !== null && cpAlone !== null ? change(margin(cp, cg.loaded), margin(cpAlone, cg.loaded), (v) => formatNumber(v, 2)) : undefined}
        stale={stale}
        hint={`At liftoff; ${cp === null ? "—" : formatNumber(margin(cp, cg.empty), 3)} cal at burnout. Negative means that the air turns the rocket away from the wind.`}
      />
    </ReadoutRow>
  );
}

interface PositionProps {
  label: string;
  /** Spoken name of the field. */
  name: string;
  unit?: UnitMeta;
  value: number;
  max: number;
  onChange: (value: number) => void;
  /** Values at which there are samples. */
  samples: readonly number[];
}

/** A number to type, with the sampled ones in a menu. A click in the charts of the other column sets it as well. */
function Position({ label, name, unit = {}, value, max, onChange, samples }: PositionProps) {
  const items = samples.map((s) => ({ label: formatQuantity(s, unit), checked: Math.abs(s - value) < 1e-6, onSelect: () => onChange(s) }));
  return (
    <span className={styles.position}>
      {label}
      <NumberField size="sm" aria-label={name} value={value} meta={unit} min={0} max={max} digits={3} onChange={(v) => v !== null && onChange(v)} />
      {items.length > 0 && <Menu trigger={<IconButton icon={ChevronDownIcon} label={`${name} of the samples`} size="sm" />} items={items} />}
    </span>
  );
}

interface AxisEndProps {
  label: string;
  unit?: string;
  choices: readonly number[];
  value: number;
  /** The axis has to reach at least this far. */
  least: number;
  onChange: (value: number) => void;
}

function AxisEnd({ label, unit = "", choices, value, least, onChange }: AxisEndProps) {
  const options = choices.filter((c) => c >= least).map((c) => ({ value: c, label: `to ${c}${unit}` }));
  return <Select size="sm" className={styles.axisEnd} aria-label={label} options={options} value={value} onChange={onChange} />;
}

// --- charts ----------------------------------------------------------------------------------------

/** From top to bottom, in each column. */
const TITLES = ["Axial force", "Normal force", "Centre of pressure"];

interface ChartsProps {
  /** Charts of a column share the cursor and the zoom. */
  columns: { xLabel: string; cursor: Playback; sync: ChartSync; charts: LineSeries[][] }[];
  /** Stations of tail and nose. */
  range: [number, number];
}

/** From zero, so that the difference between two sources looks as large as it is, unless there are values below. */
const FROM_ZERO: [number, null] = [0, null];
const isPositive = (series: readonly LineSeries[]) => series.every((s) => Array.from(s.y).every((v) => v == null || v >= -1e-9));

/** Row by row, so that charts of the same quantity stand side by side however long their legends are. */
function Charts({ columns, range }: ChartsProps) {
  return (
    <div className={`panes ${styles.charts}`}>
      {TITLES.flatMap((title, row) =>
        columns.map(({ xLabel, cursor, sync, charts }) => {
          const series = charts[row]!;
          const limits = title === "Centre of pressure" ? range : isPositive(series) ? FROM_ZERO : undefined;
          return (
            <div key={`${title}/${xLabel}`}>
              <LineChart title={title} height="fill" x={series[0]!.x!} xLabel={xLabel} series={series} sync={sync} playback={cursor} yRange={limits} />
            </div>
          );
        }),
      )}
    </div>
  );
}

