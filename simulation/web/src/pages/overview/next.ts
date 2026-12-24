import type { PageId } from "../../app/router";
import type { VehicleSpec } from "../../api/specs";
import type { FieldError, RunInfo } from "../../api/types";
import { plural } from "../../lib/format";
import { placeName } from "../../lib/path";

/** A suggestion of what to do next: a link to a page. */
export interface Step {
  id: string;
  title: string;
  text: string;
  page: PageId;
  args?: string[];
  query?: Record<string, string>;
  /** Something is wrong, as opposed to something that could be done. */
  problem?: boolean;
}

interface Situation {
  vehicle: VehicleSpec | null;
  errors: readonly FieldError[];
  runs: readonly RunInfo[];
  hasPage: (id: PageId) => boolean;
}

const MOST = 5;

/** What to do next, the most pressing first. Leaves out pages this build does not have. */
export function nextSteps({ vehicle, errors, runs, hasPage }: Situation): Step[] {
  const steps: Step[] = [];
  const finished = (kind: RunInfo["kind"]) => runs.find((r) => r.kind === kind && r.status === "done");
  const running = runs.find((r) => r.status === "running");
  const latest = runs[0];
  const flown = finished("flight");
  const trained = finished("train");

  const [error] = errors;
  if (error) {
    const text = [placeName(vehicle, error.path), error.message].filter(Boolean).join(". ");
    steps.push({ id: "fix", title: `Fix ${plural(errors.length, "problem")} in the design`, text, page: "design", problem: true });
  }
  if (latest?.status === "failed") steps.push({ id: "failed", title: `${latest.name} failed`, text: latest.error ?? "The log says why.", page: "runs", args: [latest.id], query: { tab: "log" }, problem: true });
  if (running) steps.push({ id: "watch", title: `Watch ${running.name}`, text: running.progress_text || "It is running now.", page: "runs", args: [running.id] });

  if (vehicle) {
    const mounts = vehicle.stages.flatMap((s) => s.motors);
    const steered = mounts.some((m) => m.gimbal) || vehicle.stages.some((s) => s.parts.some((p) => p.type === "fin_set" && p.control));
    if (mounts.length === 0) steps.push({ id: "motor", title: "Choose a motor", text: "Without one the vehicle can be analysed but not flown.", page: "design" });
    else if (!flown) steps.push({ id: "fly", title: `Fly ${vehicle.name}`, text: "One nominal flight shows apogee, rail exit speed and whether it is stable.", page: "fly" });
    if (steered && flown && !finished("tune")) steps.push({ id: "tune", title: "Tune the controller", text: "Check the margins of the loop and search better gains.", page: "control" });
    if (steered && flown && !trained) steps.push({ id: "train", title: "Train a policy", text: "Learn a controller through the simulator or by reinforcement learning.", page: "train" });
    if (steered && trained && !finished("evaluate")) steps.push({ id: "compare", title: "Compare the policy with the classical controller", text: `Fly ${trained.name} and a PID through the same dispersed flights.`, page: "control", query: { view: "compare" } });
    if (finished("evaluate")) steps.push({ id: "deploy", title: "Put the controller on the flight computer", text: "Export it as C++ and check that it computes the same.", page: "deploy" });
    if (flown && !finished("aero")) steps.push({ id: "aero", title: "Check the aerodynamics", text: "Solve the flow around the actual shape and correct the built-in model with it.", page: "aero" });
    if (flown && !finished("calibrate")) steps.push({ id: "calibrate", title: "Compare with a real flight", text: "Load a flight log and fit thrust, drag and wind to it.", page: "calibrate" });
  }
  const trainings = runs.filter((r) => r.kind === "train" && r.status === "done").slice(0, 3);
  if (trainings.length > 1) {
    steps.push({ id: "learning", title: `Compare the last ${trainings.length} trainings`, text: "Learning curves, results and differing settings side by side.", page: "runs", query: { compare: trainings.map((r) => r.id).join(",") } });
  }
  return steps.filter((step) => hasPage(step.page)).slice(0, MOST);
}
