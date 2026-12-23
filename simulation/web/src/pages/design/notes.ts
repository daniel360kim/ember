import type { VehicleSpec } from "../../api/specs";
import type { FieldError } from "../../api/types";
import { humanize, sentence } from "../../lib/format";
import { nodeOf, pathOfName, stagePath } from "./places";

/** A remark of the server about one place in the vehicle. */
export interface Note {
  tone: "warn" | "danger";
  text: string;
}

/** By path of the tree node they belong to. */
export type Notes = ReadonlyMap<string, readonly Note[]>;

const QUOTED = /'([^']+)'|"([^"]+)"/g;

/** The server writes its warnings as sentences that quote the components they are about. */
function placeWarning(spec: VehicleSpec, warning: string, cadParts: readonly (readonly string[])[]): [path: string, text: string] {
  for (const [i, { cad, name }] of spec.stages.entries()) {
    if (cad && warning.startsWith(`${cad.file}: `)) return [`stages.${i}.cad`, warning.slice(cad.file.length + 2)];
    const prefix = `stage '${name}': `;
    if (warning.startsWith(prefix)) return [stagePath(i), warning.slice(prefix.length)];
  }
  for (const match of warning.matchAll(QUOTED)) {
    const path = pathOfName(spec, match[1] ?? match[2]!, cadParts);
    if (path === null) continue;
    // "'nose': the wall is too thick" needs no name once it stands next to the nose.
    const rest = warning.slice(match[0].length);
    return [path, match.index === 0 && rest.startsWith(": ") ? rest.slice(2) : warning];
  }
  return ["", warning];
}

/**
 * Sorts everything the server found by the component it concerns.
 *
 * `problem`: why there is no analysis at all, when the reason is not a field.
 */
export function notesOf(spec: VehicleSpec, warnings: readonly string[], errors: readonly FieldError[], problem: string | null, cadParts: readonly (readonly string[])[] = []): Notes {
  const notes = new Map<string, Note[]>();
  const add = (path: string, note: Note) => notes.set(path, [...(notes.get(path) ?? []), note]);
  for (const { path, message } of errors) {
    const node = nodeOf(spec, path);
    const field = path.slice(node.length).split(".").filter((key) => key && !/^\d+$/.test(key)).map((key) => humanize(key).toLowerCase());
    add(node, { tone: "danger", text: sentence(field.length ? `${field.join(" ")}: ${message}` : message) });
  }
  if (problem) {
    const [path, text] = placeWarning(spec, problem, cadParts);
    add(path, { tone: "danger", text: sentence(text) });
  }
  // Warnings are about the last valid design; next to an error they would only confuse.
  if (notes.size === 0) {
    for (const warning of new Set(warnings)) {
      const [path, text] = placeWarning(spec, warning, cadParts);
      add(path, { tone: "warn", text: sentence(text) });
    }
  }
  return notes;
}
