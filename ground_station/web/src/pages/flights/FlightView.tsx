import { useMemo, useState } from "react";
import { Button, ChevronLeftIcon, EmptyState, IconButton, LoopIcon, Menu, MoreIcon, Notice, Segmented, Select, WarningIcon } from "@studio/ui";
import { SERIES } from "@studio/lib/theme";
import type { FlightInfo } from "@/api/types";
import { href, navigate, useQueryParam } from "@/app/router";
import { flightColumns } from "@/domain/flight";
import { useLive } from "@/live";
import { flightMenu, removeFlights, Rename } from "./actions";
import { factsOf } from "./figures";
import styles from "./flights.module.css";
import { flownOf, legsOf } from "./legs";
import { Replay, type Shown } from "./Replay";
import { ReplayLive } from "./ReplayLive";
import { Simulated } from "./Simulated";
import { useFlightData, type FlightData, type FlightList } from "./useFlights";
import { full, kindOf, when, whenInText } from "./words";

/** `leg`: which of the flights in the file, from 0. */
function shownOf(name: string, color: string, { data }: FlightData, leg: number): Shown | null {
  if (!data) return null;
  const rows = flightColumns(data);
  if (rows.length === 0) return null;
  const legs = legsOf(data.header.info.phases, rows.column("t")![rows.length - 1]!);
  const flown = flownOf(rows, legs[leg] ?? legs[0]!);
  return { name, color, flown, facts: factsOf(flown) };
}

/** One flight: its name and what can be done with it, and below that the flight itself. */
export function FlightView({ id, list: { flights, error: listError, reload } }: { id: string; list: FlightList }) {
  const [attempt, setAttempt] = useState(0);
  const [leg, setLeg] = useQueryParam<string>("flight", "1");
  const [other, setOther] = useQueryParam<string>("with", "");
  const loaded = useFlightData(id, attempt);
  const beside = useFlightData(other || null);
  const info = flights?.find((f) => f.id === id) ?? loaded.data?.header.info ?? null;
  const otherInfo = flights?.find((f) => f.id === other);
  const legs = useMemo(() => (loaded.data ? legsOf(loaded.data.header.info.phases, 0).length : 1), [loaded.data]);
  // Names that nobody has changed are often the same.
  const nameOf = (flight: FlightInfo | null | undefined) =>
    !flight ? "" : info?.name === otherInfo?.name ? `${flight.name}, ${whenInText(flight.created)}` : flight.name;
  const [name, otherName] = [nameOf(info), nameOf(otherInfo)];
  const main = useMemo(() => shownOf(name, SERIES[0], loaded, Number(leg) - 1), [name, loaded, leg]);
  const compared = useMemo(() => (other ? shownOf(otherName, SERIES[1], beside, 0) : null), [other, otherName, beside]);
  const recording = useLive((s) => s.recording?.id === id);

  const missing = !info && flights !== null;
  return (
    <div className={styles.view}>
      {info && <Head info={info} flights={flights ?? []} legs={legs} leg={leg} onLeg={setLeg} other={other} onOther={setOther} reload={reload} />}
      {beside.error && <Notice tone="danger">The other flight cannot be shown. {full(beside.error)}</Notice>}
      {missing ? (
        <EmptyState
          icon={WarningIcon} title={recording ? "This one is still being recorded" : "This flight is not on this computer"}
          actions={<a href={href("flights")}>All flights</a>}
        >
          {recording
            ? "It can be opened once the flight computer is disconnected."
            : "It may have been deleted, or its file was moved out of the folder of the ground station."}
        </EmptyState>
      ) : loaded.error || (!info && listError) ? (
        <EmptyState icon={WarningIcon} title="This flight cannot be shown" actions={<Button onClick={() => (setAttempt(attempt + 1), void reload())}>Try again</Button>}>
          {full(loaded.error ?? listError ?? "")}
        </EmptyState>
      ) : main && info ? (
        <Replay key={leg} info={info} main={main} other={compared} onStopComparing={() => setOther("")} onNotes={reload} />
      ) : loaded.data && !main ? (
        <EmptyState icon={WarningIcon} title="There is nothing in this file" />
      ) : (
        <EmptyState title="Reading the flight" />
      )}
    </div>
  );
}

interface HeadProps {
  info: FlightInfo;
  flights: readonly FlightInfo[];
  legs: number;
  leg: string;
  onLeg: (leg: string) => void;
  /** Id of the flight it is compared with, or empty. */
  other: string;
  onOther: (id: string) => void;
  reload: () => Promise<unknown>;
}

function Head({ info, flights, legs, leg, onLeg, other, onOther, reload }: HeadProps) {
  const [renaming, setRenaming] = useState(false);
  const [replaying, setReplaying] = useState(false);
  const others = flights.filter((f) => f.flew && f.id !== info.id);
  const remove = async () => {
    if (!(await removeFlights([info]))) return;
    await reload();
    navigate("flights");
  };
  return (
    <>
      <header className={styles.head}>
        <IconButton icon={ChevronLeftIcon} label="All flights" size="sm" onClick={() => navigate("flights")} />
        <h1 className="truncate">{info.name}</h1>
        {info.simulated && <Simulated />}
        <span className="truncate dim">
          {kindOf(info)}, {whenInText(info.created)}
        </span>
        <div className={styles.headActions}>
          {legs > 1 && (
            <Segmented
              label="Flight in this file" size="sm" value={leg} onChange={onLeg}
              options={Array.from({ length: legs }, (_, i) => ({ value: String(i + 1), label: `Flight ${i + 1}` }))}
            />
          )}
          {info.flew && others.length > 0 && (
            <Select
              className={styles.compare} size="sm" aria-label="Compare with another flight" placeholder="Compare with" value={other || null} onChange={onOther}
              options={others.map((f) => ({ value: f.id, label: f.name, hint: when(f.created) }))}
            />
          )}
          {info.kind === "recording" && info.seconds > 0 && (
            <Button size="sm" icon={LoopIcon} onClick={() => setReplaying(true)}>
              Replay as if live
            </Button>
          )}
          <Menu align="end" items={flightMenu(info, () => setRenaming(true), () => void remove())} trigger={<IconButton icon={MoreIcon} label="More" size="sm" />} />
        </div>
      </header>
      {renaming && <Rename flight={info} onRenamed={() => void reload()} onClose={() => setRenaming(false)} />}
      {replaying && <ReplayLive flight={info} onClose={() => setReplaying(false)} />}
    </>
  );
}
