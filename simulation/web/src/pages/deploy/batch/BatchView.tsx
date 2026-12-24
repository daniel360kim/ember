import { useMemo, useState } from "react";
import { api } from "../../../api/client";
import type { VehicleSpec } from "../../../api/specs";
import type { RunInfo, Schemas } from "../../../api/types";
import { href, navigate, useQueryParam } from "../../../app/router";
import { RunProgress } from "../../../domain/RunProgress";
import { equal } from "../../../lib/equal";
import { formatFixed, formatNumber, NO_VALUE, plural, sentence } from "../../../lib/format";
import { theme } from "../../../lib/theme";
import { Histogram, ScatterChart, type Marker, type ScatterCurve, type ScatterGroup } from "../../../charts";
import { useFlight } from "../../../state/flights";
import { isActive, useRun } from "../../../state/runs";
import {
  Button, ChevronLeftIcon, DataTable, DeployIcon, EmptyState, ErrorIcon, IconButton, Notice, NumberField, PlayIcon, Readout, ReadoutRow, StatusDot, StopIcon, tip, toast, useCommands, type Column,
} from "../../../ui";
import { OUTCOMES } from "../../fly/batch/batch";
import { missionOf, useBatch } from "../../fly/data";
import { GENTLE } from "../../fly/replay/facts";
import { hasPage } from "../../registry";
import type { Board } from "../board";
import styles from "../deploy.module.css";
import { usePage } from "../page";
import { conditionsText, useUsual } from "../rehearsal/conditions";
import { FlownStates } from "../rehearsal/FlownStates";
import { NothingToRelease } from "../rehearsal/NothingToRelease";
import { useLastBatch, useStartBatch, whatChanged } from "./flown";
import { releasesOf, summaryOf, verdictOf, worstFirst, type Release } from "./releases";

interface BatchProps {
  board: Board;
  schemas: Schemas;
}

export function FlyMany({ board, schemas }: BatchProps) {
  const { flights, busy, obstacle, ready, start } = useStartBatch(board, schemas);
  const disabled = obstacle !== null || !ready;
  useCommands([{ id: "deploy.many", section: "Deploy", title: `Rehearse ${flights} flights`, icon: DeployIcon, keys: "mod+enter", disabled: disabled || busy, run: start }]);
  return (
    <span {...tip(obstacle ? sentence(obstacle) : "Everything varies as much as it does from one real flight to the next", { keys: obstacle ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={DeployIcon} busy={busy} disabled={disabled} onClick={start}>
        Rehearse {flights} times
      </Button>
    </span>
  );
}

/** Many flights with the flight computer in charge: when does it release the parachute? */
export function BatchView({ board, schemas }: BatchProps) {
  const usual = useUsual(board, schemas);
  const flights = usePage((s) => s.flights);
  const { run, outdated } = useLastBatch(board);
  const [opened, open] = useQueryParam<string>("number", "");
  if (run && opened !== "") return <OneOfThem run={run} n={Math.trunc(Number(opened)) || 0} onBack={() => open("")} />;
  return (
    <div className={styles.rehearsal}>
      <div className={styles.toolbar}>
        <label className={styles.number}>
          Flights <NumberField size="sm" value={flights} min={2} max={2000} integer onChange={(n) => n !== null && usePage.setState({ flights: n })} />
        </label>
        <span className="dim truncate" {...tip(conditionsText(usual))}>
          {usual.mission.vehicle.name} in {conditionsText(usual)}, everything varied
        </span>
        {board.rocket.open && hasPage("fly") && <a href={href("fly")}>Change</a>}
      </div>
      {run ? (
        <Batch key={run} id={run} rocket={board.rocket.spec} changed={outdated ? whatChanged(board) : null} onOpen={(n) => open(String(n))} />
      ) : (
        <EmptyState icon={DeployIcon} title="Not flown yet">
          One flight in calm conditions says little about the next. Many of them, with another motor, another wind and other sensor errors each time, show how early or late the parachute can come. A hundred take a minute or two.
        </EmptyState>
      )}
    </div>
  );
}

interface BatchOfProps {
  id: string;
  rocket: VehicleSpec;
  /** What is not the same any more on board. */
  changed: string | null;
  onOpen: (n: number) => void;
}

function Batch({ id, rocket, changed, onOpen }: BatchOfProps) {
  const { info, detail, error } = useRun(id);
  if (!info) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "The flights cannot be shown" : "Loading the flights"}>
        {error && sentence(error.message)}
      </EmptyState>
    );
  }
  const flown = missionOf(detail?.config)?.vehicle;
  const outdated = changed ?? (flown && !equal(flown, rocket) ? "The design has changed" : null);
  return (
    <>
      {isActive(info) && <UnderWay info={info} />}
      {info.error && (
        <Notice tone="danger" actions={<Button size="sm" onClick={() => navigate("runs", [id], { tab: "log" })}>Show the log</Button>}>
          {sentence(info.error)}
        </Notice>
      )}
      {outdated && <Notice tone="warn">{outdated} since these flights. Rehearse them again to see what that does.</Notice>}
      {flown && <NothingToRelease vehicle={flown} />}
      <Results info={info} onOpen={onOpen} />
    </>
  );
}

function UnderWay({ info }: { info: RunInfo }) {
  const stop = () => api.runs.stop(info.id).catch((error: unknown) => toast.error("The flights could not be stopped", error));
  return (
    <div className={styles.underWay}>
      <RunProgress run={info} />
      <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void stop()}>
        {info.status === "stopping" ? "Stop at once" : "Stop"}
      </Button>
    </div>
  );
}

function Results({ info, onOpen }: { info: RunInfo; onOpen: (n: number) => void }) {
  const { data, error } = useBatch(info);
  const releases = useMemo(() => (data ? releasesOf(data.flights, data.saved) : []), [data]);
  if (releases.length === 0) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "The results cannot be shown" : isActive(info) ? "The first flights are in the air" : data ? "No flight was finished" : "Loading the results"}>
        {error && sentence(error.message)}
      </EmptyState>
    );
  }
  return <Overview info={info} releases={releases} onOpen={onOpen} />;
}

/** One flight of the batch, as it was flown. */
function OneOfThem({ run, n, onBack }: { run: string; n: number; onBack: () => void }) {
  const { data, error } = useFlight(run, n);
  useCommands([{ id: "deploy.back", section: "Deploy", title: "Back to all flights", keys: "escape", run: onBack }]);
  return (
    <div className={styles.rehearsal}>
      <div className={styles.crumbs}>
        <IconButton icon={ChevronLeftIcon} size="sm" label="All flights" onClick={onBack} />
        {n === 0 ? "Nominal flight" : `Flight ${n}`}
        {hasPage("fly") && (
          <Button size="sm" icon={PlayIcon} onClick={() => navigate("fly", [run], { flight: String(n) })}>
            Replay it
          </Button>
        )}
      </div>
      {data ? (
        <FlownStates flight={data} />
      ) : (
        <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "This flight cannot be shown" : "Loading the flight"}>
          {error && sentence(error.message)}
        </EmptyState>
      )}
    </div>
  );
}

const SECONDS = { unit: "s" };
const SPEED = { unit: "m/s" };
const TOP: Marker[] = [{ x: 0, label: "top" }];

function Overview({ info, releases, onOpen }: { info: RunInfo; releases: readonly Release[]; onOpen: (n: number) => void }) {
  const summary = useMemo(() => summaryOf(releases), [releases]);
  const { tone, title, text } = verdictOf(summary);
  const delays = useMemo(() => releases.map((r) => r.delay), [releases]);
  const { delay } = summary;
  return (
    <div className={styles.many}>
      <header className={styles.verdict}>
        <div>
          <StatusDot tone={tone}>
            <strong>{title}</strong>
          </StatusDot>
          <p>{text}</p>
        </div>
        {hasPage("fly") && (
          <Button size="sm" onClick={() => navigate("fly", [info.id])}>
            Where they land
          </Button>
        )}
      </header>
      <ReadoutRow className={styles.manyFigures}>
        <Readout label="Earliest release" value={delay ? signed(delay.min) : NO_VALUE} unit="s" hint="Counted from the top" />
        <Readout label="Latest release" value={delay ? signed(delay.max) : NO_VALUE} unit="s" hint="Counted from the top" />
        <Readout label="Before the top" value={summary.early} unit={`of ${summary.count}`} hint="Flights in which the order comes while the rocket still climbs" />
        <Readout label="Fastest opening" value={formatNumber(summary.fastest, 2)} unit="m/s" status={summary.fast > 0 ? "danger" : "ok"} hint={`Speed when the parachute opens. A thin canopy may tear from ${GENTLE} m/s on.`} />
      </ReadoutRow>
      <div className={`panes ${styles.manyPanels}`}>
        <Histogram title="When it releases" height="fill" values={delays} label="After the top" unit={SECONDS} markers={TOP} />
        <Speeds releases={releases} onOpen={onOpen} />
        <Table releases={releases} onOpen={onOpen} />
      </div>
    </div>
  );
}

const signed = (time: number): string => `${time < -0.005 ? "−" : ""}${formatFixed(Math.abs(time), 2)}`;

/** The speed at the opening against the time of the release: early and late are both fast. */
function Speeds({ releases, onOpen }: { releases: readonly Release[]; onOpen: (n: number) => void }) {
  const [groups, members, curves] = useMemo(() => {
    const known = releases.filter((r) => Number.isFinite(r.delay));
    const split = { gentle: known.filter((r) => r.speed <= GENTLE), fast: known.filter((r) => r.speed > GENTLE) };
    const points = (id: keyof typeof split, label: string, color?: string): ScatterGroup => ({ id, label, color, x: split[id].map((r) => r.delay), y: split[id].map((r) => r.speed) });
    const [from, to] = [Math.min(0, ...known.map((r) => r.delay)), Math.max(0.5, ...known.map((r) => r.delay))];
    const line: ScatterCurve = { x: [from, to], y: [GENTLE, GENTLE], label: `${GENTLE} m/s`, dashed: true };
    return [[points("gentle", "gentle"), points("fast", "may tear", theme.danger)].filter((g) => g.x.length > 0), split, [line]];
  }, [releases]);
  const pick = (group: string, index: number) => {
    const { n, saved } = members[group as keyof typeof members][index]!;
    if (saved) onOpen(n);
  };
  return <ScatterChart title="How fast it opens" height="fill" groups={groups} curves={curves} xLabel="Released after the top (s)" yLabel="Opens at (m/s)" xUnit={SECONDS} yUnit={SPEED} onPick={pick} />;
}

function Table({ releases, onOpen }: { releases: readonly Release[]; onOpen: (n: number) => void }) {
  const rows = useMemo(() => worstFirst(releases), [releases]);
  const [selected, select] = useState<number | null>(null);
  const columns = useMemo(
    (): Column<Release>[] => [
      { id: "n", header: "Flight", numeric: true, width: "76px", value: (r) => r.n, cell: (r) => (r.n === 0 ? "nominal" : r.n) },
      { id: "delay", header: "Released after the top, s", numeric: true, width: "190px", value: (r) => r.delay, cell: (r) => (Number.isFinite(r.delay) ? signed(r.delay) : "never") },
      { id: "speed", header: "Opens at, m/s", numeric: true, width: "130px", value: (r) => r.speed, cell: (r) => formatNumber(r.speed, 2) },
      { id: "outcome", header: "Outcome", value: (r) => OUTCOMES[r.outcome].label, cell: (r) => <StatusDot tone={OUTCOMES[r.outcome].tone}>{OUTCOMES[r.outcome].label}</StatusDot> },
      { id: "open", header: "", width: "48px", sortable: false, value: () => null, cell: (r) => r.saved && <IconButton icon={PlayIcon} size="sm" label={`States of flight ${r.n}`} onClick={(event) => (event.stopPropagation(), onOpen(r.n))} /> },
    ],
    [onOpen],
  );
  const openSelected = () => selected !== null && releases[selected]?.saved && onOpen(selected);
  return (
    <div className={styles.manyTable} onDoubleClick={openSelected} onKeyDown={(event) => event.key === "Enter" && openSelected()}>
      <DataTable label={`${plural(releases.length, "flight")}, those worth a look first`} columns={columns} rows={rows} rowKey={(r) => String(r.n)} selected={selected === null ? null : String(selected)} onSelect={(key) => select(Number(key))} rowHeight={26} />
    </div>
  );
}
