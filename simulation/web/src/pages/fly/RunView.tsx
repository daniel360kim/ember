import { useEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";
import { href, navigate } from "../../app/router";
import { useOverlay } from "../../domain/overlay";
import { RunProgress } from "../../domain/RunProgress";
import { download, slug } from "../../lib/dom";
import { sentence } from "../../lib/format";
import { useChannels } from "../../state/catalog";
import { isActive, useRun, useRunsStore } from "../../state/runs";
import { useRunVehicle, useVehicle } from "../../state/vehicle";
import {
  Button, confirm, DownloadIcon, EmptyState, ErrorIcon, FlyIcon, IconButton, Menu, MoreIcon, RunsIcon, SlidersIcon, StatusDot, StopIcon, toast, TrashIcon,
} from "../../ui";
import { OUTCOMES } from "./batch/batch";
import { BatchView } from "./batch/BatchView";
import { FlightSpreads } from "./batch/FlightSpreads";
import { flightCsv, missionOf, parseRef, refName, refText, useCompared, useFlown, type FlightRef } from "./data";
import styles from "./fly.module.css";
import { startFrom, usePage, withoutVehicle } from "./page";
import { factsOf, type Flown } from "./replay/facts";
import { Replay } from "./replay/Replay";
import { LaunchPreview } from "./setup/LaunchPreview";

/** A run of flights: its progress, then one flight, or the whole batch and any flight of it. */
export function RunView({ id, n }: { id: string; n: number | null }) {
  const { info, detail, error } = useRun(id);
  // Details stay in the cache when a run is deleted; the list knows.
  const listed = useRunsStore((s) => s.runs.some((r) => r.id === id));
  const [seen, setSeen] = useState(listed);
  if (listed && !seen) setSeen(true);
  const back = <Button onClick={() => navigate("fly")}>Set up a flight</Button>;
  if (seen && !listed) return <EmptyState icon={FlyIcon} title="This flight was deleted" actions={back} />;
  if (!info || (!detail && !error)) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "This flight cannot be shown" : "Loading the flight"} actions={error && back}>
        {error && sentence(error.message)}
      </EmptyState>
    );
  }
  if (info.kind !== "flight") {
    return (
      <EmptyState icon={FlyIcon} title={`${info.name} is not a flight`}>
        <a href={href("runs", [id])}>Look at it among the runs</a>
      </EmptyState>
    );
  }
  const batch = (missionOf(detail?.config)?.flights ?? 1) > 1;
  if (batch && n === null) return <BatchView info={info} mission={missionOf(detail!.config)!} head={<Head info={info} />} />;
  return <OneFlight key={`${id}:${n}`} flightRef={{ run: id, n: n ?? 0 }} batch={batch} />;
}

function OneFlight({ flightRef, batch }: { flightRef: FlightRef; batch: boolean }) {
  const { run, n } = flightRef;
  const { flown, info, error } = useFlown(flightRef);
  const { mesh, analysis } = useRunVehicle(flown?.vehicle ?? null);
  const { slots, lay } = useOverlay();
  const others = useCompared(slots).filter((o) => o.id !== refText(flightRef));
  // Only the first time it can be seen, not whenever somebody comes back to it.
  const [fresh] = useState(() => usePage.getState().fresh === run);
  const ready = flown !== null;
  useEffect(() => {
    if (ready && fresh) usePage.setState({ fresh: null });
  }, [ready, fresh]);
  if (!info) return <EmptyState title="Loading the flight" />;
  return (
    <div className={styles.run}>
      <Head info={info} n={batch ? n : null} flown={flown} />
      {flown ? (
        <Replay id={refText(flightRef)} name={refName(info, n)} flown={flown} mesh={mesh} analysis={analysis} others={others} onRemove={(id) => lay(id, false)} autoplay={fresh}>
          {batch && n > 0 && <FlightSpreads flown={flown} />}
        </Replay>
      ) : isActive(info) ? (
        <UnderWay info={info} />
      ) : (
        <NotYet info={info} error={error} />
      )}
    </div>
  );
}

/** The rocket waits on the pad while its flight is computed. */
function UnderWay({ info }: { info: RunInfo }) {
  const { detail } = useRun(info.id);
  const mission = useMemo(() => missionOf(detail?.config), [detail === null]);
  const { mesh, analysis } = useRunVehicle(mission?.vehicle ?? null);
  const progress = (
    <div className={styles.waiting}>
      <RunProgress run={info} />
    </div>
  );
  if (!mission) return progress;
  return (
    <div className={styles.pending}>
      <LaunchPreview id={info.id} vehicle={mission.vehicle} mesh={mesh} analysis={analysis} mission={mission}>
        {progress}
      </LaunchPreview>
    </div>
  );
}

/** Why there is nothing to replay: it failed, it was stopped, or it is being loaded. */
function NotYet({ info, error }: { info: RunInfo; error: Error | null }) {
  if (info.status === "failed") {
    return (
      <EmptyState icon={ErrorIcon} title="The flight could not be computed" actions={<Button icon={RunsIcon} onClick={() => navigate("runs", [info.id], { tab: "log" })}>Show the log</Button>}>
        {info.error && sentence(info.error)}
      </EmptyState>
    );
  }
  if (info.status === "stopped") return <EmptyState icon={FlyIcon} title="Stopped before it was over" />;
  return (
    <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "This flight cannot be shown" : "Loading the flight"}>
      {error && sentence(error.message)}
    </EmptyState>
  );
}

interface HeadProps {
  info: RunInfo;
  /** Number of the flight in its batch; null for the run as a whole. */
  n?: number | null;
  flown?: Flown | null;
}

function Head({ info, n = null, flown = null }: HeadProps) {
  const outcome = flown && OUTCOMES[factsOf(flown).outcome];
  const stop = () => api.runs.stop(info.id).catch((error: unknown) => toast.error("The flight could not be stopped", error));
  return (
    <header className={styles.head}>
      {n === null ? (
        <h2 className="truncate">{info.name}</h2>
      ) : (
        <h2 className="truncate">
          <a href={href("fly", [info.id])}>{info.name}</a> <span className="dim">/</span> {n === 0 ? "Nominal flight" : `Flight ${n}`}
        </h2>
      )}
      {outcome && <StatusDot tone={outcome.tone}>{outcome.label}</StatusDot>}
      {info.status === "stopped" && n === null && <StatusDot tone="neutral">Stopped</StatusDot>}
      <div className={styles.headActions}>
        {flown && <CompareWith info={info} n={n} />}
        {isActive(info) ? (
          <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void stop()}>
            {info.status === "stopping" ? "Stop at once" : "Stop"}
          </Button>
        ) : (
          <UseSettings run={info.id} name={info.name} />
        )}
        <More info={info} flown={flown} n={n} />
      </div>
    </header>
  );
}

/** Puts the settings of an earlier flight into the form, which is about the open vehicle. */
function UseSettings({ run, name }: { run: string; name: string }) {
  const { detail } = useRun(run);
  const vehicle = useVehicle((s) => s.draft?.name);
  const mission = missionOf(detail?.config);
  if (!mission || !vehicle) return null;
  const use = () => {
    startFrom({ preset: null, name, mission: { ...withoutVehicle(mission), name: "" } });
    usePage.setState({ pane: "setup", paneShown: true });
  };
  return (
    <Button size="sm" icon={SlidersIcon} onClick={use}>
      {mission.vehicle.name === vehicle ? "Use these settings" : `Use these settings for ${vehicle}`}
    </Button>
  );
}

/** Lays the flight over this one that it is most often compared with: the nominal one of its batch, or the one that was on screen before. */
function CompareWith({ info, n }: Pick<HeadProps, "info" | "n">) {
  const { slots, lay } = useOverlay();
  const before = usePage((s) => s.before[info.id]);
  const kept = useRunsStore((s) => before !== undefined && s.runs.some((r) => r.id === parseRef(before).run));
  const other = n ? info.id : n === null && kept ? before : undefined;
  if (!other || slots.includes(other)) return null;
  return (
    <Button size="sm" variant="quiet" onClick={() => lay(other, true)}>
      {n ? "Compare with the nominal flight" : "Compare with the flight before"}
    </Button>
  );
}

function More({ info, flown, n }: { info: RunInfo; flown: Flown | null; n: number | null }) {
  const { data: channels } = useChannels();
  const remove = async () => {
    if (!(await confirm({ title: `Delete ${info.name}?`, message: "The flight and its settings are deleted from the disk. This cannot be undone.", action: "Delete flight", danger: true }))) return;
    try {
      await api.runs.remove(info.id);
      navigate("fly");
    } catch (error) {
      toast.error("The flight was not deleted", error);
    }
  };
  return (
    <Menu
      align="end"
      trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />}
      items={[
        { label: "Download as CSV", icon: DownloadIcon, disabled: !flown || !channels, onSelect: () => download(flightCsv(flown!.flight, channels!), `${slug(refName(info, n ?? 0))}.csv`) },
        { label: "Log, settings and files", icon: RunsIcon, onSelect: () => navigate("runs", [info.id]) },
        "separator",
        { label: "Delete", icon: TrashIcon, danger: true, disabled: isActive(info), onSelect: () => void remove() },
      ]}
    />
  );
}
