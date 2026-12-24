import { api } from "../../api/client";
import type { DeployTarget, RunInfo, RunKind } from "../../api/types";
import { navigate } from "../../app/router";
import { runKind } from "../../domain/run";
import { download } from "../../lib/dom";
import { formatNumber, sentence } from "../../lib/format";
import { fetchQuery } from "../../state/query";
import { confirm, toast } from "../../ui";
import { hasPage } from "../registry";
import type { Checkpoint, Training } from "./data";

/** What can be done with a training and its policies, with errors shown. */

/** How other runs name a policy: a run stands for its best one, any other needs its file. */
async function sourceOf(run: string, checkpoint: Checkpoint): Promise<string> {
  if (checkpoint === "best.pt") return run;
  const { runs } = await fetchQuery("meta", api.meta);
  return `${runs}/${run}/checkpoints/${checkpoint}`;
}

/** Starts a run and goes to the page that shows it. */
async function start(kind: RunKind, config: object, failure: string): Promise<void> {
  try {
    const run = await api.runs.create(kind, config);
    const { page } = runKind(run);
    navigate(page && hasPage(page) ? page : "runs", [run.id]);
  } catch (error) {
    toast.error(failure, error, config);
  }
}

const nameOf = (run: RunInfo, checkpoint: Checkpoint): string => (checkpoint === "best.pt" ? run.name : `${run.name}, last policy`);

/** Flies a policy from a rod, with the attitude filter of the flight computer. Several flights differ like those it was trained on. */
export async function flyPolicy(run: RunInfo, training: Training, checkpoint: Checkpoint, flights: number): Promise<void> {
  const { vehicle, environment, randomization } = training;
  const config = {
    name: flights > 1 ? `${nameOf(run, checkpoint)}, ${flights} flights` : nameOf(run, checkpoint), vehicle, environment, flights, launch: { mode: "rail", rail_length: 1.8 },
    controller: { type: "policy", checkpoint: await sourceOf(run.id, checkpoint) }, estimator: { type: "mahony" }, ...(flights > 1 && { dispersions: randomization }),
  };
  await start("flight", config, "The policy could not be flown");
}

/** Flies a policy, the PID of the flight computer and an LQR through the same flights. */
export async function comparePolicy(run: RunInfo, { vehicle, environment, randomization, task }: Training, checkpoint: Checkpoint): Promise<void> {
  const name = nameOf(run, checkpoint);
  const config = {
    name: `${name} against PID and LQR`, vehicle, environment, dispersions: randomization, flights: 200, initial_tilt_deg: task.initial_tilt_deg, max_tilt_deg: task.max_tilt_deg,
    contenders: [
      { name, controller: { type: "policy", checkpoint: await sourceOf(run.id, checkpoint) } },
      { name: "PID", controller: { type: "pid" } },
      { name: "LQR", controller: { type: "lqr" } },
    ],
  };
  await start("evaluate", config, "The comparison could not be started");
}

/** Downloads a policy for another computer. */
export async function exportPolicy(run: RunInfo, checkpoint: Checkpoint, target: DeployTarget): Promise<void> {
  try {
    const { files, report } = await api.deploy.export({ run: run.id, checkpoint, target });
    for (const { name, text, base64 } of files) download(text ?? new Blob([Uint8Array.from(atob(base64!), (c) => c.charCodeAt(0))]), name);
    const { parity, notes } = report;
    const worst = parity && Math.max(...Object.values(parity).map((d) => d.largest_deg));
    const checked = worst === null ? "Nobody has compared it with the original, because there is no compiler here" : `On the same readings its nozzle angles differ by ${worst < 0.001 ? "less than 0.001" : `up to ${formatNumber(worst, 1)}`}° from the original`;
    toast.success(`Exported ${files.map((f) => f.name).join(" and ")}`, { detail: [checked, ...notes].map((note) => `${sentence(note).replace(/\.$/, "")}.`).join(" ") });
  } catch (error) {
    toast.error("The policy could not be exported", error);
  }
}

export async function stopTraining(run: RunInfo): Promise<void> {
  await api.runs.stop(run.id).catch((error: unknown) => toast.error("The training could not be stopped", error));
}

/** Goes on where a training was stopped. */
export async function resumeTraining(run: RunInfo): Promise<void> {
  await api.runs.resume(run.id).catch((error: unknown) => toast.error("The training could not be continued", error));
}

export async function deleteTraining(run: RunInfo): Promise<void> {
  if (!(await confirm({ title: `Delete ${run.name}?`, message: "The policies, the flights and the numbers of this training are deleted from the disk. This cannot be undone.", action: "Delete training", danger: true }))) return;
  try {
    await api.runs.remove(run.id);
    navigate("train");
  } catch (error) {
    toast.error("The training was not deleted", error);
  }
}
