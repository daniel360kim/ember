import { api } from "../../api/client";
import type { DeployTarget, RunInfo, RunKind } from "../../api/types";
import { navigate } from "../../app/router";
import { differenceText, saveFile, worstDifference } from "../../domain/exports";
import { runKind } from "../../domain/run";
import { policyName, sourceOf, type Checkpoint, type Training } from "../../domain/training";
import { sentence } from "../../lib/format";
import { confirm, toast } from "../../ui";
import { hasPage } from "../registry";

/** What can be done with a training and its policies, with errors shown. */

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

/** Flies a policy from a rod, with the attitude filter of the flight computer. Several flights differ like those it was trained on, and one has what is corrected in all of these. */
export async function flyPolicy(run: RunInfo, training: Training, checkpoint: Checkpoint, flights: number): Promise<void> {
  const { vehicle, environment, randomization } = training;
  const config = {
    name: flights > 1 ? `${policyName(run, checkpoint)}, ${flights} flights` : policyName(run, checkpoint), vehicle, environment, flights, launch: { mode: "rail", rail_length: 1.8 },
    controller: { type: "policy", checkpoint: await sourceOf(run.id, checkpoint) }, estimator: { type: "mahony" }, dispersions: randomization,
  };
  await start("flight", config, "The policy could not be flown");
}

/** Flies a policy, the PID of the flight computer and an LQR through the same flights. */
export async function comparePolicy(run: RunInfo, { vehicle, environment, randomization, task }: Training, checkpoint: Checkpoint): Promise<void> {
  const name = policyName(run, checkpoint);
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
    files.forEach(saveFile);
    const worst = worstDifference(report);
    const checked = worst === null ? "Nobody has compared it with the original, because there is no compiler here" : `On the same readings its nozzle angles differ by ${differenceText(worst)} from the original`;
    toast.success(`Exported ${files.map((f) => f.name).join(" and ")}`, { detail: [checked, ...report.notes].map((note) => `${sentence(note).replace(/\.$/, "")}.`).join(" ") });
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
