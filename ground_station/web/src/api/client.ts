/** Typed calls for every endpoint in types.ts. Failures throw an ApiError that carries what the server said. */

import { ApiError, isAbort } from "@studio/api/client";
import { decodeEmb1, type Container } from "@studio/api/emb1";
import type { AssistantView, CommandName, CommandResult, ConnectRequest, FlightInfo, Gains, Meta, MountKind, Port } from "./types";

export { ApiError, errorMessage, isAbort } from "@studio/api/client";

/** What is said wherever the program behind this page does not answer. */
export const NOT_RUNNING = "The ground station program is not running";

export interface FlightHeader {
  info: FlightInfo;
  columns: string[];
}

/** What one can do to the simulated rocket. */
export interface SimRequest {
  launch?: true;
  lean?: [number, number];
  battery?: boolean;
  card?: boolean;
  mount?: MountKind;
  /** Faults: a sensor that does not answer is noticed when the board starts, frozen ones repeat their last values. */
  imu_fault?: boolean;
  baro_fault?: boolean;
  frozen?: boolean;
  /** The battery is there, but its voltage does not reach the board. */
  gauge_fault?: boolean;
  restart?: true;
  unplug?: true;
}

interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  signal?: AbortSignal;
}

/** The `detail` of an error answer: a sentence, or a list of complaints about single fields. */
export function detailOf(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((d: { msg?: unknown }) => d?.msg).filter((m): m is string => typeof m === "string");
    if (messages.length) return messages.join("; ");
  }
  return `The ground station answered with error ${status}`;
}

async function request(path: string, { method = "GET", body, signal }: RequestOptions = {}): Promise<Response> {
  const isForm = body instanceof FormData;
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, {
      method,
      signal: signal ?? null,
      headers: body === undefined || isForm ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? null : isForm ? body : JSON.stringify(body),
    });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError(NOT_RUNNING, 0);
  }
  if (response.ok) return response;
  throw new ApiError(detailOf(await response.json().catch(() => null), response.status), response.status);
}

const json = async <T>(path: string, options?: RequestOptions): Promise<T> => (await request(path, options)).json() as Promise<T>;
const done = async (path: string, options?: RequestOptions): Promise<void> => void (await request(path, options));
const seg = encodeURIComponent;

export const api = {
  meta: () => json<Meta>("meta"),
  ports: (signal?: AbortSignal) => json<Port[]>("ports", { signal }),
  connect: (to: ConnectRequest) => done("connect", { method: "POST", body: to }),
  disconnect: () => done("disconnect", { method: "POST" }),
  sim: (what: SimRequest) => done("sim", { method: "POST", body: what }),
  /** `run` in live/commands.ts is the same with refusals and failures in one form. */
  command: (name: CommandName, args: object = {}) => json<CommandResult>("command", { method: "POST", body: { name, args } }),

  flights: {
    list: () => json<FlightInfo[]>("flights"),
    /** Columns of FAST and more, thinned to at most `n` rows. Give it to `flightColumns`. */
    data: async (id: string, n?: number, signal?: AbortSignal): Promise<Container<FlightHeader>> =>
      decodeEmb1<FlightHeader>(await (await request(`flights/${seg(id)}/data${n ? `?n=${n}` : ""}`, { signal })).arrayBuffer()),
    change: (id: string, changes: { name?: string; notes?: string }) => done(`flights/${seg(id)}`, { method: "PATCH", body: changes }),
    remove: (id: string) => done(`flights/${seg(id)}`, { method: "DELETE" }),
    add: (file: File) => {
      const form = new FormData();
      form.append("file", file);
      return json<FlightInfo>("flights", { method: "POST", body: form });
    },
    /** Addresses for download links. */
    csvUrl: (id: string) => `/api/flights/${seg(id)}/csv`,
    fileUrl: (id: string) => `/api/flights/${seg(id)}/file`,
  },

  gains: {
    save: (name: string, set: { x: Gains; y: Gains }) => done(`gains/${seg(name)}`, { method: "PUT", body: set }),
    remove: (name: string) => done(`gains/${seg(name)}`, { method: "DELETE" }),
  },

  checklist: {
    write: (items: string[]) => done("checklist", { method: "PUT", body: { items } }),
    tick: (id: string, ticked: boolean) => done(`checklist/${seg(id)}`, { method: "POST", body: { done: ticked } }),
  },

  /** Checks and items of the own list, by id. */
  override: (ids: readonly string[], on: boolean) => done("override", { method: "POST", body: { ids, on } }),

  assistant: {
    view: () => json<AssistantView>("assistant"),
    say: (text: string) => done("assistant", { method: "POST", body: { text } }),
    stop: () => done("assistant/stop", { method: "POST" }),
    reset: () => done("assistant/reset", { method: "POST" }),
    /** `word` is what the operator has typed, when the question wants one. */
    answer: (id: string, ok: boolean, word?: string) => done("assistant/answer", { method: "POST", body: { id, ok, word } }),
  },
};
