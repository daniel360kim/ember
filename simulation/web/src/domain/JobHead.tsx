import type { ReactNode } from "react";
import { api } from "../api/client";
import type { RunInfo } from "../api/types";
import { navigate } from "../app/router";
import { formatDuration, sentence } from "../lib/format";
import { isActive, useRun } from "../state/runs";
import { useVehicle } from "../state/vehicle";
import { Button, ChevronLeftIcon, confirm, IconButton, Menu, MoreIcon, Notice, ResetIcon, RunsIcon, StopIcon, toast, TrashIcon } from "../ui";
import styles from "./jobhead.module.css";
import { runDuration, RunStatusLabel } from "./run";
import { RunProgress } from "./RunProgress";

interface JobHeadProps {
  run: RunInfo;
  /** Goes to where such jobs are set up. */
  onBack: () => void;
  /** Puts the settings of this run into the form. */
  onRepeat: () => void;
  children?: ReactNode;
}

/** Name and state of a job, and what can be done with it. */
export function JobHead({ run, onBack, onRepeat, children }: JobHeadProps) {
  const stop = () => api.runs.stop(run.id).catch((error: unknown) => toast.error("The job could not be stopped", error));
  const remove = async () => {
    if (!(await confirm({ title: `Delete ${run.name}?`, message: "Its results are deleted from the disk. This cannot be undone.", action: "Delete", danger: true }))) return;
    try {
      await api.runs.remove(run.id);
      onBack();
    } catch (error) {
      toast.error(`${run.name} was not deleted`, error);
    }
  };
  const active = isActive(run);
  const { detail } = useRun(run.id);
  const flown = (detail?.config as { vehicle?: { name?: string } } | undefined)?.vehicle?.name;
  const open = useVehicle((s) => s.draft?.name);
  return (
    <>
      <header className={styles.head}>
        <IconButton icon={ChevronLeftIcon} label="Back to the setup" size="sm" onClick={onBack} />
        <h2 className="truncate">{run.name}</h2>
        <RunStatusLabel run={run} />
        {!active && run.started && <span className="dim">{formatDuration(runDuration(run))}</span>}
        {flown && flown !== open && <span className="truncate dim">about {flown}</span>}
        <div className={styles.actions}>
          {children}
          {active && (
            <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void stop()}>
              {run.status === "stopping" ? "Stop at once" : "Stop"}
            </Button>
          )}
          <Menu
            align="end"
            trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />}
            items={[
              { label: "Set up another one like this", icon: ResetIcon, onSelect: onRepeat },
              { label: "Log, settings and files", icon: RunsIcon, onSelect: () => navigate("runs", [run.id]) },
              "separator",
              { label: "Delete", icon: TrashIcon, danger: true, disabled: active, onSelect: () => void remove() },
            ]}
          />
        </div>
      </header>
      {active && (
        <div className={styles.progress}>
          <RunProgress run={run} />
        </div>
      )}
      {run.error && <Notice tone="danger">{sentence(run.error)}</Notice>}
    </>
  );
}
