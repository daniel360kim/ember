import { humanize } from "./format";

/** Addresses inside a JSON document, and immutable edits at them. */

export type Path = readonly (string | number)[];

/** "stages.0.body.1.length", the form the server reports errors in. */
export const pathKey = (path: Path): string => path.join(".");

export function getIn(value: unknown, path: Path): unknown {
  let v = value;
  for (const key of path) {
    if (v === null || typeof v !== "object") return undefined;
    v = (v as Record<string | number, unknown>)[key];
  }
  return v;
}

/**
 * What a person would call the place at a dotted path: the named thing it belongs to and the
 * field, "Airframe: wall thickness" for "stages.0.body.1.wall_thickness".
 */
export function placeName(document: unknown, path: string): string {
  let owner = "";
  let field: string[] = [];
  const keys = path.split(".").filter(Boolean);
  keys.forEach((key, i) => {
    const name = getIn(document, [...keys.slice(0, i + 1), "name"]);
    if (typeof name === "string" && name) [owner, field] = [name, []];
    else field.push(/^\d+$/.test(key) ? String(Number(key) + 1) : humanize(key).toLowerCase());
  });
  return [owner, field.join(" ")].filter(Boolean).join(": ");
}

/** Copy of `value` with `next` at `path`. Everything off the path keeps its identity. */
export function setIn<T>(value: T, path: Path, next: unknown): T {
  if (path.length === 0) return next as T;
  const [key, ...rest] = path as [string | number, ...(string | number)[]];
  if (Array.isArray(value)) {
    const copy = value.slice();
    copy[Number(key)] = setIn(copy[Number(key)], rest, next);
    return copy as T;
  }
  const object = (value ?? {}) as Record<string, unknown>;
  return { ...object, [key]: setIn(object[key], rest, next) } as T;
}

export const insertAt = <T>(list: readonly T[], index: number, item: T): T[] => [...list.slice(0, index), item, ...list.slice(index)];

export const removeAt = <T>(list: readonly T[], index: number): T[] => list.filter((_, i) => i !== index);

export function moveItem<T>(list: readonly T[], from: number, to: number): T[] {
  return insertAt(removeAt(list, from), to, list[from]!);
}
