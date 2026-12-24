import { useMemo, useState } from "react";
import type { VehicleSpec } from "../../../api/specs";
import type { LogReading } from "../../../api/types";
import { LineChart, useChartSync, type Marker } from "../../../charts";
import { isSteered } from "../../../domain/controllers";
import { formatNumber, sentence } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { useVehicle } from "../../../state/vehicle";
import { Badge, IconButton, Menu, MoreIcon, Notice, PlusIcon, Readout, ReadoutRow, Segmented, SplitPane, TrashIcon } from "../../../ui";
import styles from "../calibrate.module.css";
import { deleteLog } from "../data";
import { changeSettings, chooseLog, type LogSettings } from "../page";
import { differenceText, liftoffText } from "../words";
import { kindOf, unknownLabel } from "../unknowns";
import { ColumnTable } from "./ColumnTable";
import { endOf, peaksOf, signalCharts } from "./signals";

interface LogViewProps {
  log: LogReading;
  settings: LogSettings;
  vehicle: VehicleSpec;
}

const G = 9.80665;
const NONE: number[] = [];

/** A log as it was understood: its signals, and for a table what its columns are. */
export function LogView({ log, settings, vehicle }: LogViewProps) {
  const analysis = useVehicle((s) => s.analysis);
  const burn = Math.max(0, ...(analysis?.motors ?? []).map((m) => m.burn_time));
  const table = log.preview.length > 0 && <ColumnTable log={log} how={settings.how} onChange={(how) => changeSettings(log.id, { how })} />;
  const signals = <Signals log={log} burn={burn} steered={isSteered(vehicle)} />;
  return (
    <div className={styles.log}>
      <header className={styles.head}>
        <h2 className="truncate">{log.id}</h2>
        {log.simulated && <Badge>simulated</Badge>}
        <div className={styles.headActions}>
          <Menu
            align="end"
            trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />}
            items={[{ label: "Open another log", icon: PlusIcon, onSelect: () => chooseLog(null) }, "separator", { label: "Delete the log", icon: TrashIcon, danger: true, onSelect: () => void deleteLog(log.id) }]}
          />
        </div>
      </header>
      {log.simulated && <WhatWasPutIn log={log} />}
      {!log.problem && <Facts log={log} />}
      {log.problem && <Notice tone="danger">{problemText(log.problem)}</Notice>}
      {log.notes.length > 0 && !log.problem && <Notice>{log.notes.map(sentence).join(". ")}.</Notice>}
      <div className={styles.logBody}>
        {log.problem ? (
          table
        ) : table ? (
          <SplitPane id="calibrate.columns" direction="column" fixed="second" size={196} min={90} max={700}>
            {[signals, table]}
          </SplitPane>
        ) : (
          signals
        )}
      </div>
    </div>
  );
}

/** The server speaks of the fields of a configuration. On this page there are other ways to help. */
function problemText(problem: string): string {
  if (problem.startsWith("no launch found")) return "No launch was found: the log shows neither a climb nor a push. Correct what the columns are and their units, or set the liftoff by hand in the setup.";
  if (/holds no usable quantity|which column .* is the time/.test(problem)) return "The titles do not say enough about the columns. Say below which one is the time, and what the others are.";
  return sentence(problem);
}

/** Tells a simulated flight from a real one, and what a calibration of it should find. */
function WhatWasPutIn({ log }: { log: LogReading }) {
  const { data: known } = useParameters();
  if (!known) return null;
  const { vehicle, parameters } = log.simulated!;
  const said = Object.entries(parameters).map(([name, value]) => `${unknownLabel(name).toLowerCase()} ${[value].flat().filter((v) => v !== 0).map((v) => differenceText(kindOf(name, known), v)).join(" and ")}`);
  return (
    <p className={styles.putIn}>
      Not a real flight, but one of a simulated {vehicle} that is not quite like its file: {said.join(", ")}. A calibration should find that.
    </p>
  );
}

function Facts({ log }: { log: LogReading }) {
  const { liftoff, apogee, signals } = log;
  const { height, force } = peaksOf(log);
  const rate = (name: string) => signals[name] && `${formatNumber(signals[name].rate, 3)} Hz`;
  return (
    <div className={styles.facts}>
      <ReadoutRow>
        {height !== null && <Readout label="Highest point" value={formatNumber(height, 4)} unit="m" hint="Above the pad, as the instrument shows it" />}
        {height !== null && apogee !== null && liftoff && <Readout label="Reached after" value={formatNumber(apogee - liftoff.time, 3)} unit="s" />}
        {force !== null && <Readout label="Largest force" value={formatNumber(force / G, 3)} unit="g" hint="Until the highest point" />}
        {liftoff && <Readout label="Liftoff" value={liftoffText(liftoff)} unit="s" hint={`On the clock of the log, ${liftoff.uncertainty > 0 ? `give or take ${formatNumber(liftoff.uncertainty, 1)} s. Recognised by this: ${liftoff.method}` : liftoff.method}`} />}
        {(rate("altitude") || rate("specific_force.z")) && <Readout label="Samples" value={rate("altitude") ?? rate("specific_force.z")} hint={Object.values(signals).map((s) => `${s.label}: ${formatNumber(s.rate, 3)} Hz`).join("\n")} />}
      </ReadoutRow>
    </div>
  );
}

type Span = "burn" | "climb" | "all";

/** `burn`: how long the motor should burn, s. A steered rocket is compared until then, any other one until the top. */
function Signals({ log, burn, steered }: { log: LogReading; burn: number; steered: boolean }) {
  const sync = useChartSync();
  const [chosen, choose] = useState<Span | null>(null);
  const charts = useMemo(() => signalCharts(log), [log]);
  const start = log.liftoff?.time ?? 0;
  const end = endOf(log);
  const top = log.apogee === null ? end : log.apogee - start;
  const spans = [
    ...(burn > 0 && burn < 0.8 * top ? [{ value: "burn" as const, label: "Burn", until: 1.1 * burn + 0.2 }] : []),
    ...(top < 0.9 * end ? [{ value: "climb" as const, label: "Climb", until: 1.08 * top + 0.5 }] : []),
    { value: "all" as const, label: "All", until: end },
  ];
  const span = spans.find((s) => s.value === (chosen ?? (steered ? "burn" : "climb"))) ?? spans.at(-1)!;
  const until = Math.min(end, span.until);
  const markers = useMemo((): Marker[] => [{ x: 0, label: "liftoff" }, ...(top < end - 0.5 ? [{ x: top, label: "highest point" }] : [])], [top, end]);
  const unnamed = useMemo(() => markers.map((m) => ({ ...m, label: "" })), [markers]);
  const range = useMemo((): [number, number] => [-0.1 * Math.min(until, 10), until], [until]);
  return (
    <div className={styles.signals}>
      <header>
        <h3 className="section">Signals</h3>
        {spans.length > 1 && <Segmented label="Part of the flight" size="sm" options={spans} value={span.value} onChange={choose} />}
      </header>
      <div className={styles.chartList} style={{ gridTemplateRows: `repeat(${charts.length}, minmax(min-content, 1fr))` }}>
        {charts.map(({ id, title, series }, i) => (
          <LineChart key={id} title={title} height="fill" x={NONE} xLabel="Time since liftoff (s)" series={series} markers={i === 0 ? markers : unnamed} xRange={range} sync={sync} />
        ))}
      </div>
    </div>
  );
}
