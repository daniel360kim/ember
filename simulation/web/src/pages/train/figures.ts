import type { RunInfo } from "../../api/types";
import { percentText, resultOf, type Training } from "../../domain/training";
import { formatDuration, formatNumber } from "../../lib/format";
import type { Tone } from "../../ui";
import { stepsParts } from "./words";

/** A number by which a training is judged, next to what the PID gets. */
export interface Figure {
  id: string;
  label: string;
  value: string;
  unit?: string;
  /** What puts it into perspective: "PID 98.4 %". */
  beside?: string;
  hint?: string;
  status?: Tone;
}

interface Circumstances {
  task: Training["task"];
  /** s between two control steps. */
  period: number;
  /** Iterations it was given. */
  iterations: number;
  /** Control steps per second in the last iteration, while it is running. */
  speed: number | null;
}

/** Next to the control steps: how fast it flies, or in the end how much that was. */
const flownText = (steps: number, period: number, speed: number | null): Pick<Figure, "beside" | "hint"> =>
  speed === null
    ? { beside: formatDuration(steps * period), hint: "Control steps of all rockets together, and how long one rocket would have to fly for them" }
    : { beside: `${stepsParts(speed)[0]}/s`, hint: "Control steps of all rockets together, and how many there are in a second" };

/** The main numbers of a training. */
export function headlineOf(info: RunInfo, { task, period, iterations, speed }: Circumstances): Figure[] {
  const { best, reference, env_steps: steps, minutes, iterations: done } = resultOf(info);
  if (!best) return [];
  const pid = reference?.pid;
  const landing = task.type === "landing";
  const upright = landing || task.guidance.type === "vertical";
  const goal = landing ? `touch down slower than ${formatNumber(task.touchdown_speed)} m/s and within ${formatNumber(task.touchdown_tilt_deg)}° of upright` : `keep the nose within ${formatNumber(task.max_tilt_deg)}° of ${upright ? "the vertical" : "where it should point"} until burnout`;
  // Within a flight or two of the PID is as good; how many fly in an evaluation decides what more would mean.
  const against = (ours: number, theirs: number | undefined, slack: number): Tone | undefined => (theirs === undefined ? undefined : ours >= theirs - slack ? "ok" : "warn");
  return [
    { id: "success", label: landing ? "Landed" : "Held to burnout", value: percentText(best.success_rate), unit: "%", beside: pid && !landing ? `PID ${percentText(pid.success_rate)}` : undefined, status: landing ? undefined : against(best.success_rate, pid?.success_rate, 0.01), hint: `Flights of the evaluation that ${goal}, with the best policy` },
    { id: "cost", label: "Cost of a flight", value: formatNumber(best.cost, 3), beside: pid && `PID ${formatNumber(pid.cost, 3)}`, status: against(-best.cost, pid && -pid.cost, 0), hint: "What it is trained to make small: tilt, rates and nozzle motion, summed over the flight" },
    { id: "tilt", label: "Largest tilt", value: formatNumber(best.tilt_p95, 2), unit: "°", beside: pid && `PID ${formatNumber(pid.tilt_p95, 2)}`, hint: `19 of 20 flights stay below it.${upright ? ` A flight ends as lost at ${formatNumber(task.max_tilt_deg)}°.` : ""}` },
    ...(done ? [{ id: "best", label: "Best after", value: String(best.iteration), beside: `of ${done === iterations ? iterations : `${done} iterations`}`, hint: "Iteration of the best evaluation. Its policy is kept, whatever happens later." }] : []),
    ...(steps ? [{ id: "steps", label: "Flown", value: stepsParts(steps)[0], unit: stepsParts(steps)[1], ...flownText(steps, period, speed) }] : []),
    ...(minutes === undefined ? [] : [{ id: "time", label: "Trained for", value: formatDuration(60 * minutes) }]),
  ];
}
