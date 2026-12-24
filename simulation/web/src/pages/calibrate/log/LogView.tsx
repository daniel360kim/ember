import { useMemo, useState } from "react";
import type { VehicleSpec } from "../../../api/specs";
import type { LogReading, Note } from "../../../api/types";
import { LineChart, useChartSync, type Marker } from "../../../charts";
import { isSteered } from "../../../domain/controllers";
import { formatNumber, sentence } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { useVehicle } from "../../../state/vehicle";
import { Badge, IconButton, Menu, MoreIcon, Notice, PlusIcon, Readout, ReadoutRow, Segmented, SplitPane, TrashIcon } from "../../../ui";
import styles from "../calibrate.module.css";
import { deleteLog } from "../data";
import { changeSettings, chooseLog, type LogSettings } from "../page";
import { liftoffText, namedDifference } from "../words";
import { kindOf } from "../unknowns";
import { ColumnTable } from "./ColumnTable";
import { extentOf, peaksOf, signalCharts, type SignalChart } from "./signals";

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
  const charts = useMemo(() => signalCharts(log), [log]);
  const signals = charts.length > 0 && <Signals log={log} charts={charts} burn={burn} steered={isSteered(vehicle)} />;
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
      {log.problem && <Notice tone="danger">{problemText(log.problem, charts.length > 0)}</Notice>}
      {log.notes.length > 0 && signals && <Notice>{log.notes.map((note) => sentence(note.text)).join(". ")}.</Notice>}
      <div className={styles.logBody}>
        {table && signals ? (
          <SplitPane id="calibrate.columns" direction="column" fixed="second" size={196} min={90} max={700}>
            {[signals, table]}
          </SplitPane>
        ) : (
          table || signals
        )}
      </div>
    </div>
  );
}

/** The server speaks of the fields of a configuration. On this page there are other ways to help. `seen`: some of the signals are on screen. */
function problemText({ key, text }: Note, seen: boolean): string {
  switch (key) {
    case "launch":
      return `No launch was found: the log shows neither a climb nor a push. Correct what the columns are and their units, or ${seen ? "read off when the signals start to change and " : ""}set the liftoff by hand in the setup.`;
    case "columns":
      return "The titles do not say enough about the columns. Say below which one is the time, and what the others are.";
    default:
      return `${sentence(text)}.`;
  }
}

/** Tells a simulated flight from a real one, and what a calibration of it should find. */
function WhatWasPutIn({ log }: { log: LogReading }) {
  const { data: known } = useParameters();
  if (!known) return null;
  const { vehicle, parameters } = log.simulated!;
  const said = Object.entries(parameters).map(([name, value]) => namedDifference(name, kindOf(name, known), [value].flat().filter((v) => v !== 0)));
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
function Signals({ log, charts, burn, steered }: { log: LogReading; charts: SignalChart[]; burn: number; steered: boolean }) {
  const sync = useChartSync();
  const [chosen, choose] = useState<Span | null>(null);
  const launched = log.liftoff !== null;
  const [begin, end] = extentOf(log);
  const top = log.apogee === null ? end : log.apogee - (log.liftoff?.time ?? 0);
  const spans = [
    ...(launched && burn > 0 && burn < 0.8 * top ? [{ value: "burn" as const, label: "Burn", until: 1.1 * burn + 0.2 }] : []),
    ...(launched && top < 0.9 * end ? [{ value: "climb" as const, label: "Climb", until: 1.08 * top + 0.5 }] : []),
    { value: "all" as const, label: "All", until: end },
  ];
  const span = spans.find((s) => s.value === (chosen ?? (steered ? "burn" : "climb"))) ?? spans.at(-1)!;
  const until = Math.min(end, span.until);
  const markers = useMemo((): Marker[] => (launched ? [{ x: 0, label: "liftoff" }, ...(top < end - 0.5 ? [{ x: top, label: "highest point" }] : [])] : []), [launched, top, end]);
  const unnamed = useMemo(() => markers.map((m) => ({ ...m, label: "" })), [markers]);
  const range = useMemo((): [number, number] => [launched ? -0.1 * Math.min(until, 10) : begin, until], [launched, begin, until]);
  return (
    <div className={styles.signals}>
      <header>
        <h3 className="section">Signals</h3>
        {spans.length > 1 && <Segmented label="Part of the flight" size="sm" options={spans} value={span.value} onChange={choose} />}
      </header>
      <div className={styles.chartList} style={{ gridTemplateRows: `repeat(${charts.length}, minmax(min-content, 1fr))` }}>
        {charts.map(({ id, title, series }, i) => (
          <LineChart key={id} title={title} height="fill" x={NONE} xLabel={launched ? "Time since liftoff (s)" : "On the clock of the log (s)"} series={series} markers={i === 0 ? markers : unnamed} xRange={range} sync={sync} />
        ))}
      </div>
    </div>
  );
}
