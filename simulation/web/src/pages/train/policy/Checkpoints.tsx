import { useState } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { cx } from "../../../lib/dom";
import { formatNumber } from "../../../lib/format";
import { Button, CompareIcon, DeployIcon, DownloadIcon, FlyIcon, Menu, type MenuEntry } from "../../../ui";
import { hasPage } from "../../registry";
import { comparePolicy, exportPolicy, flyPolicy } from "../actions";
import type { Checkpoint, Evaluation, Training } from "../data";
import styles from "../train.module.css";
import { percentText } from "../words";

interface CheckpointsProps {
  run: RunInfo;
  training: Training;
  evaluations: Record<Checkpoint, Evaluation | null>;
  chosen: Checkpoint;
  onChoose: (checkpoint: Checkpoint) => void;
}

const NAMES: Record<Checkpoint, string> = { "best.pt": "Best", "last.pt": "Last" };

/** The policies that a training has saved, with what their evaluation measured, and what to do with the chosen one. */
export function Checkpoints({ run, training, evaluations, chosen, onChoose }: CheckpointsProps) {
  const [busy, setBusy] = useState<string | null>(null);
  const [best, last] = [evaluations["best.pt"], evaluations["last.pt"]];
  const same = best?.iteration === last?.iteration;
  const saved = (Object.keys(NAMES) as Checkpoint[]).filter((name) => evaluations[name] && !(same && name === "last.pt"));
  const landing = training.task.type === "landing";
  const act = async (name: string, action: () => Promise<void>) => {
    setBusy(name);
    await action();
    setBusy(null);
  };
  if (saved.length === 0) return null;
  const exports: MenuEntry[] = [
    { label: "C++ for the flight computer", icon: DownloadIcon, onSelect: () => void act("export", () => exportPolicy(run, chosen, "cpp")) },
    { label: "ONNX", icon: DownloadIcon, onSelect: () => void act("export", () => exportPolicy(run, chosen, "onnx")) },
    { label: "TorchScript", icon: DownloadIcon, onSelect: () => void act("export", () => exportPolicy(run, chosen, "torchscript")) },
    ...(hasPage("deploy") ? (["separator", { label: "Rehearse on the flight computer", icon: DeployIcon, onSelect: () => navigate("deploy", [run.id]) }] as const) : []),
  ];
  return (
    <section className={styles.checkpoints}>
      <table>
        <thead>
          <tr>
            <th scope="col">Saved policies</th>
            <th scope="col">Cost</th>
            <th scope="col">{landing ? "Landed" : "Held"}</th>
            <th scope="col">Tilt</th>
          </tr>
        </thead>
        <tbody>
          {saved.map((name) => {
            const { iteration, cost, success_rate, tilt_p95 } = evaluations[name]!;
            return (
              <tr key={name} data-chosen={name === chosen || undefined}>
                <th scope="row">
                  <label>
                    <input type="radio" name={`checkpoint ${run.id}`} checked={name === chosen} onChange={() => onChoose(name)} />
                    {same ? "Best and last" : NAMES[name]} <span className="dim">iteration <span className="num">{iteration}</span></span>
                  </label>
                </th>
                <td className="num">{formatNumber(cost, 3)}</td>
                <td className="num">{percentText(success_rate)} %</td>
                <td className="num">{formatNumber(tilt_p95, 2)}°</td>
              </tr>
            );
          })}
        </tbody>
      </table>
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
