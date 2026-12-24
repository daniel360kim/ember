import { useState } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { SavedPolicies } from "../../../domain/SavedPolicies";
import type { Checkpoint, SavedPolicy, Training } from "../../../domain/training";
import { cx } from "../../../lib/dom";
import { Button, CompareIcon, DeployIcon, DownloadIcon, FlyIcon, Menu, type MenuEntry } from "../../../ui";
import { hasPage } from "../../registry";
import { comparePolicy, exportPolicy, flyPolicy } from "../actions";
import styles from "../train.module.css";

interface CheckpointsProps {
  run: RunInfo;
  training: Training;
  policies: Record<Checkpoint, SavedPolicy | null>;
  chosen: Checkpoint;
  onChoose: (checkpoint: Checkpoint) => void;
}

/** The policies that a training has saved, and what to do with the chosen one. */
export function Checkpoints({ run, training, policies, chosen, onChoose }: CheckpointsProps) {
  const [busy, setBusy] = useState<string | null>(null);
  const landing = training.task.type === "landing";
  const act = async (name: string, action: () => Promise<void>) => {
    setBusy(name);
    await action();
    setBusy(null);
  };
  if (!policies["best.pt"]) return null;
  const exports: MenuEntry[] = [
    { label: "C++ for the flight computer", icon: DownloadIcon, onSelect: () => void act("export", () => exportPolicy(run, chosen, "cpp")) },
    { label: "ONNX", icon: DownloadIcon, onSelect: () => void act("export", () => exportPolicy(run, chosen, "onnx")) },
    { label: "TorchScript", icon: DownloadIcon, onSelect: () => void act("export", () => exportPolicy(run, chosen, "torchscript")) },
    ...(hasPage("deploy") ? (["separator", { label: "Take it to the flight computer", icon: DeployIcon, onSelect: () => navigate("deploy", [run.id], { checkpoint: chosen === "best.pt" ? null : chosen }) }] as const) : []),
  ];
  return (
    <section className={styles.checkpoints}>
      <SavedPolicies run={run} policies={policies} landing={landing} chosen={chosen} onChoose={onChoose} />
      <div className={styles.checkpointActions}>
        <Button size="sm" icon={FlyIcon} busy={busy === "fly"} disabled={landing} onClick={() => void act("fly", () => flyPolicy(run, training, chosen, 1))}>
          Fly it
        </Button>
        <Button size="sm" busy={busy === "many"} disabled={landing} onClick={() => void act("many", () => flyPolicy(run, training, chosen, 200))}>
          Fly 200 times
        </Button>
        <Button size="sm" icon={CompareIcon} busy={busy === "compare"} disabled={landing} onClick={() => void act("compare", () => comparePolicy(run, training, chosen))}>
          Compare
        </Button>
        <Menu align="end" trigger={<Button size="sm" icon={DownloadIcon} busy={busy === "export"}>Export</Button>} items={exports} />
      </div>
      {landing && <p className={cx("dim", styles.note)}>A landing cannot be flown from a rail or rod. Watch it on the left.</p>}
    </section>
  );
}
