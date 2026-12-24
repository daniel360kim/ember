import type { PolicyExport } from "../api/types";
import { download } from "../lib/dom";
import { formatNumber } from "../lib/format";

/** A policy written for another computer: its files, and how far it is from the original. */

export type ExportedFile = PolicyExport["files"][number];

export const saveFile = ({ name, text, base64 }: ExportedFile): void => download(text ?? new Blob([Uint8Array.from(atob(base64!), (c) => c.charCodeAt(0))]), name);

/** Largest angle, deg, by which its nozzle commands are off on any of the readings compared; null if nobody has compared them. */
export const worstDifference = ({ parity }: Pick<PolicyExport["report"], "parity">): number | null => parity && Math.max(...Object.values(parity).map((d) => d.largest_deg));

/** "less than 0.001°" or "up to 0.004°" */
export const differenceText = (deg: number): string => (deg < 0.001 ? "less than 0.001°" : `up to ${formatNumber(deg, 1)}°`);
