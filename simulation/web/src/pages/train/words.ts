import { formatNumber } from "../../lib/format";

/** How the numbers of a training are written, the same everywhere. */

/** Control steps as [number, unit]: ["1.2 M", "steps"] */
export const stepsParts = (steps: number): [string, string] => [steps >= 1e6 ? `${formatNumber(steps / 1e6, 3)} M` : steps >= 1e3 ? `${formatNumber(steps / 1e3, 3)} k` : formatNumber(steps, 3), "steps"];

/** "1.2 M steps" */
export const stepsText = (steps: number): string => stepsParts(steps).join(" ");
