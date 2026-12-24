import { useCallback, useSyncExternalStore } from "react";

/**
 * Addresses look like #/runs/20260114-101500-policy-ab12?tab=log. They live behind the hash
 * so that any address works whatever the server does with unknown paths.
 */
export type PageId = "overview" | "design" | "aero" | "fly" | "control" | "train" | "runs" | "deploy" | "calibrate";

export interface Route {
  page: string;
  /** Path segments after the page. */
  args: string[];
  query: Record<string, string>;
}

type Query = Record<string, string | null | undefined>;

export function parseRoute(hash: string): Route {
  const [path = "", search = ""] = hash.replace(/^#?\/?/, "").split("?", 2);
  const [page = "", ...args] = path.split("/").filter(Boolean).map(decodeURIComponent);
  return { page: page || "overview", args, query: Object.fromEntries(new URLSearchParams(search)) };
}

/** Address of a page, for links. Null and empty query values are left out. */
export function href(page: PageId, args: string[] = [], query: Query = {}): string {
  const path = [page, ...args].map(encodeURIComponent).join("/");
  const search = new URLSearchParams(Object.entries(query).filter((e): e is [string, string] => Boolean(e[1]))).toString();
  return `#/${path}${search ? `?${search}` : ""}`;
}

export function navigate(page: PageId, args?: string[], query?: Query): void {
  location.hash = href(page, args, query);
}

/** Aborts when the user goes elsewhere. Another choice within a page, as with `useQueryParam`, does not count. */
export function leaving(): AbortSignal {
  const left = new AbortController();
  addEventListener("hashchange", () => left.abort(), { once: true });
  return left.signal;
}

let current: { hash: string; route: Route } | null = null;
const listeners = new Set<() => void>();

/** Where the application is right now. Components use `useRoute`, which follows it. */
export function currentRoute(): Route {
  if (current?.hash !== location.hash) current = { hash: location.hash, route: parseRoute(location.hash) };
  return current.route;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  addEventListener("hashchange", listener);
  return () => {
    listeners.delete(listener);
    removeEventListener("hashchange", listener);
  };
}

export const useRoute = (): Route => useSyncExternalStore(subscribe, currentRoute);

/**
 * A choice kept in the address, such as the open tab, so that it survives a reload and can
 * be linked to. Changing it does not add a step to the browser history.
 */
export function useQueryParam<T extends string>(name: string, fallback: T): [T, (value: T) => void] {
  const { query } = useRoute();
  const set = useCallback(
    (value: T) => {
      const route = currentRoute();
      history.replaceState(null, "", href(route.page as PageId, route.args, { ...route.query, [name]: value === fallback ? null : value }));
      listeners.forEach((listener) => listener());
    },
    [name, fallback],
  );
  return [(query[name] as T | undefined) ?? fallback, set];
}
