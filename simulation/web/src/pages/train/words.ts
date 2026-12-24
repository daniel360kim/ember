import { formatNumber } from "../../lib/format";

/** How the numbers of a training are written, the same everywhere. */

/** A share in percent, without the unit. Near the top one more digit counts. */
export const percentText = (share: number): string => formatNumber(100 * share, share >= 0.95 && share < 1 ? 3 : 2);

/** The cost of a policy as a multiple of what the PID costs on the same flights. */
export const costText = (cost: number, pid: number): string => `cost ${formatNumber(cost / pid, 2)} × PID`;

/** Control steps as [number, unit]: ["1.2 M", "steps"] */
export const stepsParts = (steps: number): [string, string] => [steps >= 1e6 ? `${formatNumber(steps / 1e6, 3)} M` : steps >= 1e3 ? `${formatNumber(steps / 1e3, 3)} k` : formatNumber(steps, 3), "steps"];

/** "1.2 M steps" */
export const stepsText = (steps: number): string => stepsParts(steps).join(" ");
