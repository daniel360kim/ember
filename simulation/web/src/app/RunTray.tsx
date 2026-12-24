import { useRef, useState } from "react";
import { api } from "../api/client";
import type { RunInfo } from "../api/types";
import { runKind, RunStatusLabel, timeLeft } from "../domain/run";
import { formatAgo, formatDuration, plural } from "../lib/format";
import { pageOf } from "../pages/registry";
import { isActive, useRuns } from "../state/runs";
import { Button, IconButton, Popover, Progress, StopIcon, toast } from "../ui";
import { href } from "./router";
import styles from "./shell.module.css";

const RECENT = 5;

/** Jobs that are running now, visible from every page. */
export function RunTray() {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const runs = useRuns();
  const active = runs.filter(isActive);
  const shown = [...active, ...runs.filter((r) => !isActive(r)).slice(0, Math.max(0, RECENT - active.length))];
  const progress = active.reduce((sum, r) => sum + r.progress, 0) / (active.length || 1);
  return (
    <>
      <button ref={button} type="button" className={styles.barButton} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
        {active.length > 0 ? (
          <>
            <span className={styles.trayProgress}>
              <Progress value={progress} label="Progress of running jobs" />
            </span>
            {plural(active.length, "job")} running
          </>
        ) : (
          "No jobs running"
        )}
      </button>
      {open && (
        <Popover anchor={button.current} align="end" onClose={() => setOpen(false)} className={styles.trayPanel}>
          <div className={styles.trayList}>
            {shown.map((run) => (
              <TrayRun key={run.id} run={run} onOpen={() => setOpen(false)} />
            ))}
            {shown.length === 0 && <p className={styles.panelMessage}>Flights, training runs and other jobs appear here while they work.</p>}
          </div>
          <div className={styles.panelFooter}>
            <Button
              size="sm"
              variant="quiet"
              onClick={() => {
                setOpen(false);
                location.hash = href("runs");
              }}
            >
              All runs
            </Button>
          </div>
        </Popover>
      )}
    </>
  );
}

function TrayRun({ run, onOpen }: { run: RunInfo; onOpen: () => void }) {
  const { icon: IconShape, label } = runKind(run);
  const left = timeLeft(run);
  return (
    <div className={styles.trayRun}>
      <IconShape size={15} />
      <a href={href(pageOf(run), [run.id])} className={`truncate ${styles.trayName}`} onClick={onOpen}>
        {run.name}
      </a>
      {isActive(run) ? (
        <IconButton
          icon={StopIcon}
          size="sm"
          label={run.status === "stopping" ? "Stop at once" : "Stop"}
          onClick={() => void api.runs.stop(run.id).catch((e: unknown) => toast.error(`Could not stop ${run.name}`, e))}
        />
      ) : (
        <span className="dim">{formatAgo(run.ended ?? run.created)}</span>
      )}
      {isActive(run) && (
        <span className={styles.trayBar}>
          <Progress value={run.status === "queued" ? null : run.progress} label={`Progress of ${run.name}`} />
        </span>
      )}
      <span className={styles.trayDetail}>
        {isActive(run) ? <span className="truncate">{run.progress_text || label}</span> : <RunStatusLabel run={run} />}
        {left !== null && <span className="num">{formatDuration(left)} left</span>}
      </span>
    </div>
  );
}
