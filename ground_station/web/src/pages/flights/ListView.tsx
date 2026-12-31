import { useMemo, useRef, useState, type MouseEvent } from "react";
import { cx, useSize } from "@studio/lib/dom";
import { formatDateTime, plural } from "@studio/lib/format";
import { score } from "@studio/lib/search";
import {
  Button, CompareIcon, confirm, DataTable, EmptyState, IconButton, Menu, MoreIcon, Notice, SearchField, Segmented, tip, toast, Toggle, TrashIcon, WarningIcon, type Column,
} from "@studio/ui";
import { api } from "@/api/client";
import type { FlightInfo } from "@/api/types";
import { href, navigate, useQueryParam } from "@/app/router";
import { clockTime, digits, fileSize } from "@/domain/format";
import { isHot } from "@/domain/phases";
import { useLive } from "@/live";
import { flightMenu, removeFlights, Rename } from "./actions";
import styles from "./flights.module.css";
import { legsOf } from "./legs";
import { PhaseStrip } from "./PhaseStrip";
import { Simulated } from "./Simulated";
import type { FlightList } from "./useFlights";
import { full, isUnreadable, kindOf, when } from "./words";

const SOURCES = [{ value: "all", label: "All" }, { value: "real", label: "Real" }, { value: "simulated", label: "Simulated" }] as const;
type Source = (typeof SOURCES)[number]["value"];

/** From this many on there is a field to search by name. */
const MANY = 8;
const ROW = 46;
/** Narrower than this, px, the phase a flight got to is only drawn, so that its name has room. */
const TIGHT = 700;

/** Every flight on this computer, to open, compare and tidy up. */
export function ListView({ flights, error, reload }: FlightList) {
  const [source, setSource] = useQueryParam<Source>("source", "all");
  const [flew, setFlew] = useQueryParam<"" | "yes">("flew", "");
  const [text, setText] = useState("");
  const [ticked, setTicked] = useState<ReadonlySet<string>>(new Set());
  const [renaming, setRenaming] = useState<FlightInfo | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const width = useSize(box)?.width ?? 1000;

  const shown = useMemo(
    () =>
      (flights ?? []).filter(
        (f) => (source === "all" || f.simulated === (source === "simulated")) && (!flew || f.flew) && (!text || score(`${f.name} ${f.notes}`, text) > 0),
      ),
    [flights, source, flew, text],
  );
  const chosen = shown.filter((f) => ticked.has(f.id));
  const remove = async (which: readonly FlightInfo[]) => {
    if (!(await removeFlights(which))) return;
    setTicked(new Set());
    await reload();
  };
  const showAll = () => {
    setSource("all");
    setFlew("");
    setText("");
  };

  const columns = useMemo((): Column<FlightInfo>[] => {
    const all: (Column<FlightInfo> & { from?: number })[] = [
      { id: "name", header: "Name", value: (f) => f.name, cell: (f) => <Name flight={f} /> },
      { id: "created", header: "When", width: "128px", value: (f) => f.created, cell: (f) => <span {...tip(formatDateTime(f.created))}>{when(f.created)}</span> },
      {
        id: "seconds", header: "Length", width: "72px", numeric: true, from: 620, hint: "How long the file is, with the time on the ground",
        value: (f) => (isUnreadable(f) ? null : f.seconds), cell: (f) => (isUnreadable(f) ? "–" : clockTime(f.seconds)),
      },
      {
        id: "highest", header: "Highest", width: "88px", numeric: true,
        value: (f) => (f.flew ? f.highest : null), cell: (f) => <Figure value={f.flew ? digits(f.highest, "altitude") : null} unit="m" />,
      },
      {
        id: "fastest", header: "Climb", width: "92px", numeric: true, from: TIGHT, hint: "Fastest climb",
        value: (f) => (f.flew ? f.fastest : null), cell: (f) => <Figure value={f.flew ? digits(f.fastest, "climb") : null} unit="m/s" />,
      },
      {
        id: "phases", header: "Got as far as", width: width < TIGHT ? "108px" : "176px", from: 560, sortable: false,
        value: () => null, cell: (f) => <PhaseStrip flight={f} word={width >= TIGHT} />,
      },
      {
        id: "menu", header: "", width: "44px", sortable: false, value: () => null,
        cell: (f) => (
          <Menu
            align="end" items={flightMenu(f, () => setRenaming(f), () => void remove([f]))}
            trigger={<IconButton icon={MoreIcon} label={`What to do with ${f.name}`} size="sm" />}
          />
        ),
      },
    ];
    return all.filter((column) => width >= (column.from ?? 0));
  }, [width]);

  /** A row is a large target. What is in it comes first. */
  const openRow = (event: MouseEvent) => {
    const target = event.target as Element;
    if (!event.currentTarget.contains(target) || target.closest("a, button, input, label")) return;
    target.closest("tbody tr")?.querySelector("a")?.click();
  };

  return (
    <div className={styles.list} ref={box}>
      <NowRecording onEnded={reload} />
      {error && flights && (
        <Notice tone="danger" actions={<Button size="sm" onClick={() => void reload()}>Try again</Button>}>
          The list may be old. {full(error)}
        </Notice>
      )}
      <div className={styles.bar}>
        {chosen.length > 0 ? (
          <>
            <strong>{plural(chosen.length, "flight")} chosen</strong>
            <Compare flights={chosen} />
            <Button size="sm" icon={TrashIcon} onClick={() => void remove(chosen)}>
              Delete
            </Button>
            <Button size="sm" variant="quiet" onClick={() => setTicked(new Set())}>
              Choose none
            </Button>
          </>
        ) : (
          <>
            <Segmented label="Where they come from" size="sm" options={SOURCES} value={source} onChange={setSource} />
            <Toggle label="Only those that flew" checked={flew === "yes"} onChange={(on) => setFlew(on ? "yes" : "")} />
            <span className={cx("dim", styles.count)}>
              {flights && flights.length > 0 && (shown.length === flights.length ? plural(shown.length, "flight") : `${shown.length} of ${flights.length}`)}
            </span>
            {(flights?.length ?? 0) >= MANY && (
              <SearchField size="sm" className={styles.search} value={text} onChange={setText} placeholder="Name or notes" aria-label="Search by name or notes" />
            )}
          </>
        )}
      </div>
      <div className={styles.table} onClick={openRow}>
        {flights === null ? (
          error ? (
            <EmptyState icon={WarningIcon} title="The flights could not be read" actions={<Button onClick={() => void reload()}>Try again</Button>}>
              {full(error)}
            </EmptyState>
          ) : (
            <EmptyState title="Reading the flights" />
          )
        ) : flights.length === 0 ? (
          <EmptyState title="No flights yet">
            Whatever a flight computer sends is recorded by itself and appears here once it is disconnected. Logs of the SD card and files from
            elsewhere can be added, too: drop them here.
          </EmptyState>
        ) : (
          <DataTable
            label="Flights" columns={columns} rows={shown} rowKey={(f) => f.id} rowHeight={ROW} checked={ticked} onCheckedChange={setTicked}
            empty={<EmptyState title="No flight is like that" actions={<Button onClick={showAll}>Show all {flights.length}</Button>} />}
          />
        )}
      </div>
      {renaming && <Rename flight={renaming} onRenamed={() => void reload()} onClose={() => setRenaming(null)} />}
    </div>
  );
}

function Name({ flight }: { flight: FlightInfo }) {
  const [problem] = flight.problems;
  const legs = legsOf(flight.phases, flight.seconds).length;
  const more = [kindOf(flight), ...(legs > 1 ? [`${legs} flights`] : []), fileSize(flight.size)].join(", ");
  return (
    <div className={styles.name}>
      <span className={styles.nameLine}>
        <a className="truncate" data-flew={flight.flew || undefined} href={href("flights", [flight.id])}>
          {flight.name}
        </a>
        {flight.simulated && <Simulated />}
        {problem && <WarningIcon size={13} className={styles.problemMark} />}
      </span>
      <span className={cx("truncate", styles.about)} {...tip([...flight.problems.map(full), `File: ${flight.id}`].join(" "))}>
        {more}
        {problem && <span className={styles.problem}>{problem}</span>}
      </span>
    </div>
  );
}

const Figure = ({ value, unit }: { value: string | null; unit: string }) =>
  value === null ? (
    <span className="dim">–</span>
  ) : (
    <>
      {value} <span className={styles.unit}>{unit}</span>
    </>
  );

function Compare({ flights }: { flights: readonly FlightInfo[] }) {
  const flown = flights.filter((f) => f.flew);
  const why = flights.length !== 2 ? "Choose two flights to compare them" : flown.length < 2 ? "Both have to have flown" : null;
  // The older one is what the newer one is compared with.
  return (
    <span {...tip(why ?? undefined)}>
      <Button size="sm" icon={CompareIcon} disabled={why !== null} onClick={() => navigate("flights", [flown[0]!.id], { with: flown[1]!.id })}>
        Compare
      </Button>
    </span>
  );
}

/** What is being recorded is not in the list yet, and somebody who has just landed looks for it here. */
function NowRecording({ onEnded }: { onEnded: FlightList["reload"] }) {
  const recording = useLive((s) => s.recording && { id: s.recording.id, seconds: s.recording.seconds, error: s.recording.error });
  const phases = useLive((s) => s.board.phases);
  const [ending, setEnding] = useState(false);
  if (!recording || recording.error) return null;
  const phase = phases?.at(-1)?.phase ?? null;
  const mayEnd = async () =>
    !isHot(phase) ||
    phase === "LANDED" ||
    (await confirm({
      title: "Disconnect while it is armed?", message: "Without the connection the flight computer cannot be disarmed from here.", action: "Disconnect", danger: true,
    }));
  const end = async () => {
    if (!(await mayEnd())) return;
    setEnding(true);
    try {
      await api.disconnect();
      const list = await onEnded();
      if (list?.some((f) => f.id === recording.id)) navigate("flights", [recording.id]);
      else toast.info("Nothing was kept", { detail: "It was too short, or nothing flew on the simulated board." });
    } catch (error) {
      toast.error("Could not disconnect", error);
    }
    setEnding(false);
  };
  return (
    <div className={styles.recording}>
      <span className={styles.recordingDot} />
      <span className="truncate">
        Recording now, <span className="num">{clockTime(recording.seconds)}</span> so far. It appears here once you disconnect.
      </span>
      <Button size="sm" busy={ending} onClick={() => void end()}>
        Disconnect and open it
      </Button>
    </div>
  );
}
