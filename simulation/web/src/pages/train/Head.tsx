import { useState } from "react";
import type { RunInfo } from "../../api/types";
import { navigate } from "../../app/router";
import { RunStatusLabel } from "../../domain/run";
import { resultOf, type Training } from "../../domain/training";
import { isActive } from "../../state/runs";
import { Button, FlyIcon, IconButton, Menu, MoreIcon, PlayIcon, RunsIcon, SlidersIcon, StopIcon, TrainIcon, TrashIcon, type MenuEntry } from "../../ui";
import { deleteTraining, flyPolicy, resumeTraining, stopTraining } from "./actions";
import { hasBudgetLeft } from "./data";
import { startFrom, usePage, withoutVehicle } from "./page";
import styles from "./train.module.css";

/** Name and state of a training, and what can be done with it. */
export function Head({ info, training }: { info: RunInfo; training: Training }) {
  const result = resultOf(info);
  const [busy, setBusy] = useState(false);
  const active = isActive(info);
  const unfinished = (info.status === "stopped" || info.status === "failed") && result.best !== undefined && hasBudgetLeft(training, result);
  const settings = (from: string | null) => {
    const { init_from: before, ...own } = withoutVehicle(training);
    startFrom({ preset: null, name: info.name, training: { ...own, init_from: from ?? before, name: "" } });
    usePage.setState({ pane: "setup", paneShown: true });
  };
  const fly = async () => {
    setBusy(true);
    await flyPolicy(info, training, "best.pt", 1);
    setBusy(false);
  };
  const items: MenuEntry[] = [
    { label: "Use these settings", icon: SlidersIcon, onSelect: () => settings(null) },
    { label: "Go on from its best policy", icon: TrainIcon, disabled: !result.best, onSelect: () => settings(info.id) },
    { label: "Settings and files", icon: RunsIcon, onSelect: () => navigate("runs", [info.id]) },
    "separator",
    { label: "Delete", icon: TrashIcon, danger: true, disabled: active, onSelect: () => void deleteTraining(info) },
  ];
  return (
    <header className={styles.head}>
      <h2 className="truncate">{info.name}</h2>
      <RunStatusLabel run={info} />
      <div className={styles.headActions}>
        {active && (
          <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void stopTraining(info)}>
            {info.status === "stopping" ? "Stop at once" : "Stop"}
          </Button>
        )}
        {unfinished && (
          <Button size="sm" icon={PlayIcon} onClick={() => void resumeTraining(info)}>
            Continue
          </Button>
        )}
        {result.best && training.task.type === "ascent" && (
          <Button size="sm" icon={FlyIcon} busy={busy} onClick={() => void fly()}>
            Fly the best policy
          </Button>
        )}
        <Menu align="end" trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />} items={items} />
      </div>
    </header>
  );
}
