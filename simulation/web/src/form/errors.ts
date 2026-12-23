import type { FieldError } from "../api/types";
import { variantOf, type Shape } from "./schema";

/** How much of a path the form can show: the longest prefix that leads to a field of the document. */
export function shownPart(shape: Shape, value: unknown, path: readonly string[], omit: readonly string[] = []): string[] {
  let node: Shape | undefined = shape;
  let v = value;
  const shown: string[] = [];
  for (const [i, key] of path.entries()) {
    if (node?.kind === "union") node = variantOf(node, v)?.shape;
    if (!node || v === null || typeof v !== "object") break;
    let next: Shape | undefined;
    if (node.kind === "object") next = i === 0 && omit.includes(key) ? undefined : node.fields.find((f) => f.name === key)?.shape;
    else if (node.kind === "list") next = Number(key) < (v as unknown[]).length ? node.item : undefined;
    else if (node.kind === "tuple") next = node.items[Number(key)];
    else if (node.kind === "map") next = key in v ? node.value : undefined;
    if (!next) break;
    shown.push(key);
    node = next;
    v = (v as Record<string, unknown>)[key];
  }
  return shown;
}

/** Validation failures by the place where the form shows them. */
export class ErrorMap {
  private readonly byPath = new Map<string, string[]>();

  /**
   * Keeps the errors under `at` and makes their paths relative to it. An error whose field is
   * not on the form goes to the closest one that is, and to "" when there is none.
   */
  constructor(errors: readonly FieldError[], at: string, shape: Shape, value: unknown, omit: readonly string[] = []) {
    const prefix = at ? `${at}.` : "";
    for (const { path, message } of errors) {
      if (path !== at && !path.startsWith(prefix)) continue;
      const parts = path.slice(prefix.length).split(".").filter(Boolean);
      const shown = shownPart(shape, value, parts, omit);
      const rest = parts.slice(shown.length).join(".");
      const key = shown.join(".");
      this.byPath.set(key, [...(this.byPath.get(key) ?? []), rest ? `${rest}: ${message}` : message]);
    }
  }

  at(path: string): string[] {
    return this.byPath.get(path) ?? [];
  }

  /** Number of errors at or below a path. */
  under(path: string): number {
    let n = 0;
    for (const [key, messages] of this.byPath) if (key === path || key.startsWith(`${path}.`)) n += messages.length;
    return n;
  }
}
