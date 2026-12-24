/** Where several JSON documents disagree. */
export interface Difference {
  path: string;
  /** One per document; undefined where it has no such field. */
  values: unknown[];
}

function leaves(value: unknown, path: string, into: Map<string, unknown>): void {
  const plainList = Array.isArray(value) && value.every((v) => v === null || typeof v !== "object");
  if (value === null || typeof value !== "object" || plainList) into.set(path, value);
  else for (const [key, child] of Object.entries(value)) leaves(child, path ? `${path}.${key}` : key, into);
}

export function differences(documents: unknown[], omit: readonly string[] = []): Difference[] {
  const flat = documents.map((document) => {
    const map = new Map<string, unknown>();
    leaves(document, "", map);
    return map;
  });
  const paths = [...new Set(flat.flatMap((map) => [...map.keys()]))].filter((path) => !omit.includes(path));
  return paths.map((path) => ({ path, values: flat.map((map) => map.get(path)) })).filter(({ values }) => new Set(values.map((v) => JSON.stringify(v))).size > 1);
}

/** Whether two JSON documents say the same. */
export const same = (a: unknown, b: unknown): boolean => differences([a, b]).length === 0;
