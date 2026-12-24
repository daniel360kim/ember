import { useState, type ReactNode } from "react";
import { navigate, useQueryParam } from "../../app/router";
import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";
import { MEDIAN, resultsOf } from "../../domain/figures";
import { LogView } from "../../domain/LogView";
import { runDuration, runKind, RunStatusLabel } from "../../domain/run";
import { RunProgress } from "../../domain/RunProgress";
import { formatDateTime, formatDuration } from "../../lib/format";
import { isActive, useMetrics, useRun, useRunLog } from "../../state/runs";
import {
  ArrowRightIcon, Badge, Button, confirm, EmptyState, ErrorIcon, IconButton, Notice, PencilIcon, Readout, StopIcon, TabPanel, Tabs, TextField, toast, TrashIcon, type Tab,
} from "../../ui";
import { hasPage } from "../registry";
import { ConfigView } from "./ConfigView";
import { FilesView } from "./FilesView";
import { FlightCharts } from "./FlightCharts";
import { MetricsView } from "./MetricsView";
import styles from "./runs.module.css";

type TabId = "metrics" | "flight" | "log" | "config" | "files";

export function RunDetail({ id }: { id: string }) {
  const { info, detail, error } = useRun(id);
  const { table, loaded } = useMetrics(id);
  const { rows: log } = useRunLog(id);
  const [tab, setTab] = useQueryParam<TabId | "">("tab", "");
  if (!info) {
    return error ? (
      <EmptyState icon={ErrorIcon} title="This run cannot be shown">
        {error.message}
      </EmptyState>
    ) : (
      <EmptyState title="Loading the run" />
    );
  }

  const isFlight = info.kind === "flight";
  const files = (detail?.artifacts.length ?? 0) + (detail?.checkpoints.length ?? 0);
  const tabs: Tab<TabId>[] = [
    ...(isFlight ? [{ id: "flight" as const, label: Number(info.summary.flights ?? 1) > 1 ? "Nominal flight" : "Flight" }] : [{ id: "metrics" as const, label: "Metrics", count: table.measures.length || undefined }]),
    { id: "log", label: "Log", count: log.length || undefined },
    { id: "config", label: "Configuration" },
    { id: "files", label: "Files", count: files || undefined },
  ];
  const fallback: TabId = info.status === "failed" ? "log" : isFlight ? "flight" : "metrics";
  const current = tabs.find((t) => t.id === tab)?.id ?? fallback;
  const content: Record<TabId, () => ReactNode> = {
    metrics: () => <MetricsView run={info} table={table} loaded={loaded} />,
    flight: () => <FlightCharts run={info} />,
    log: () => <LogView rows={log} live={isActive(info)} />,
    config: () => (detail ? <ConfigView config={detail.config} name={info.name} /> : null),
    files: () => (detail ? <FilesView detail={detail} /> : null),
  };
  return (
    <div className={styles.detail}>
      <Head run={info} />
      <Facts run={info} />
      {isActive(info) && (
        <div className={styles.progress}>
          <RunProgress run={info} />
        </div>
      )}
      {info.error && <Notice tone="danger">{info.error}</Notice>}
      <Figures summary={info.summary} />
      <Tabs className={styles.tabs} label="Parts of the run" tabs={tabs} active={current} onChange={(t) => setTab(t === fallback ? "" : t)} />
      <TabPanel className={styles.body} label={tabs.find((t) => t.id === current)!.label}>
        {content[current]()}
      </TabPanel>
    </div>
  );
}

function Head({ run }: { run: RunInfo }) {
  const [name, setName] = useState<string | null>(null);
  const { page, label } = runKind(run);
  const rename = async () => {
    const wanted = name?.trim();
    setName(null);
    if (!wanted || wanted === run.name) return;
    await api.runs.rename(run.id, wanted).catch((error: unknown) => toast.error("The run was not renamed", error));
  };
  const stop = () => api.runs.stop(run.id).catch((error: unknown) => toast.error("The run could not be stopped", error));
  const remove = async () => {
    if (!(await confirm({ title: `Delete ${run.name}?`, message: "Its metrics, results and checkpoints are deleted from the disk. This cannot be undone.", action: "Delete run", danger: true }))) return;
    try {
      await api.runs.remove(run.id);
      navigate("runs");
    } catch (error) {
      toast.error("The run was not deleted", error);
    }
  };
  return (
    <header className={styles.head}>
      <div className={styles.title}>
        {name === null ? (
          <>
            <h2 className="truncate">{run.name}</h2>
            <IconButton icon={PencilIcon} label="Rename" size="sm" onClick={() => setName(run.name)} />
          </>
        ) : (
          <form onSubmit={(event) => (event.preventDefault(), void rename())}>
            <TextField autoFocus aria-label="Name of the run" value={name} onChange={setName} onBlur={() => void rename()} onKeyDown={(event) => event.key === "Escape" && setName(null)} />
          </form>
        )}
      </div>
      <Badge>{label}</Badge>
      <RunStatusLabel run={run} />
      <div className={styles.headActions}>
        {page && hasPage(page) && (
          <Button size="sm" icon={ArrowRightIcon} onClick={() => navigate(page, [run.id])}>
            Open in {page.charAt(0).toUpperCase() + page.slice(1)}
          </Button>
        )}
        {isActive(run) ? (
          <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void stop()}>
            {run.status === "stopping" ? "Stop at once" : "Stop"}
          </Button>
        ) : (
          <IconButton icon={TrashIcon} label="Delete run" size="sm" onClick={() => void remove()} />
        )}
      </div>
    </header>
  );
}

function Facts({ run }: { run: RunInfo }) {
  const { git, versions } = run;
  return (
    <div className={styles.facts}>
      <span>Started {formatDateTime(run.started ?? run.created)}</span>
      {run.ended && <span>Took {formatDuration(runDuration(run))}</span>}
      {run.status === "stopped" && run.progress < 1 && <span>Stopped at {Math.round(100 * run.progress)} %</span>}
      {git?.commit && (
        <span>
          Commit <span className="num">{git.commit.slice(0, 7)}</span>
          {git.dirty && " with local changes"}
        </span>
      )}
      {versions?.torch && <span>torch {versions.torch}</span>}
      <span className="num">{run.id}</span>
    </div>
  );
}

/** Two rows; summaries of batches can be long. */
const FEW = 10;

function Figures({ summary }: { summary: RunInfo["summary"] }) {
  const [all, setAll] = useState(false);
  const results = resultsOf(summary);
  if (results.length === 0) return null;
  const more = results.length - FEW;
  return (
    <div className={styles.figures}>
      {(all ? results : results.slice(0, FEW)).map(({ key, label, text, range }) => (
        <div key={key}>
          <Readout size="sm" label={label} value={text} unit={range && "median"} hint={range && MEDIAN} />
          {range && <p className={`num ${styles.range}`}>{range}</p>}
        </div>
      ))}
      {more > 0 && (
        <Button size="sm" variant="quiet" onClick={() => setAll(!all)}>
          {all ? "Fewer" : `${more} more`}
        </Button>
      )}
    </div>
  );
}
