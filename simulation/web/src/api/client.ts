/** Typed calls for every endpoint in docs/studio-api.md. Failures throw an ApiError. */

import { decodeEmb1, type Container } from "./emb1";
import type { Atmosphere, EnvironmentSpec, GrainMotor, MissionSpec, VehicleSpec } from "./specs";
import type {
  AeroDatabaseFile, AeroRequest, AeroResult, AeroRun, Analysis, AtmosphereProfile, CadReport, ChannelInfo, ControlRequest, DeployTarget, FieldError, FlightBatch, FlightHeader, FlowHeader,
  GrainMotorResult, ImportedWeather, LogRow, Materials, MeshComponent, Meta, MetricsRow, MissionDocument, MissionSummary, MotorCurve, MotorRef, MotorSummary, ParameterInfo, Rows, RunDetail,
  RunInfo, RunKind, Schemas, VehicleDocument, VehicleImport, VehicleSummary,
} from "./types";

export class ApiError extends Error {
  /** HTTP status, or 0 when the server could not be reached. */
  readonly status: number;
  /** Validation failures by path; empty for every other kind of error. */
  readonly errors: FieldError[];

  constructor(message: string, status: number, errors: FieldError[] = []) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errors = errors;
  }
}

export const isAbort = (error: unknown): boolean => error instanceof DOMException && error.name === "AbortError";

export const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

export type ExportFormat = "yaml" | "step" | "stl" | "ork";

interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  signal?: AbortSignal;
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
    throw new ApiError("The Ember server does not answer. Is \"ember studio\" still running?", 0);
  }
  if (!response.ok) throw await failure(response);
  return response;
}

async function failure(response: Response): Promise<ApiError> {
  const text = await response.text();
  try {
    const { detail, errors } = JSON.parse(text) as { detail?: unknown; errors?: FieldError[] };
    if (typeof detail === "string") return new ApiError(detail, response.status, errors ?? []);
  } catch {
    // Not our JSON: a proxy or a crash page. The status line says more than its body.
  }
  return new ApiError(`${response.status} ${response.statusText || "Server error"}`, response.status);
}

async function json<T>(path: string, options?: RequestOptions): Promise<T> {
  return (await request(path, options)).json() as Promise<T>;
}

async function binary<Header>(path: string, options?: RequestOptions): Promise<Container<Header>> {
  return decodeEmb1<Header>(await (await request(path, options)).arrayBuffer());
}

function query(values: Record<string, string | number | undefined>): string {
  const entries = Object.entries(values).filter(([, v]) => v !== undefined && v !== "");
  return entries.length ? `?${new URLSearchParams(entries.map(([k, v]) => [k, String(v)]))}` : "";
}

function upload(file: File, fields: Record<string, string | undefined> = {}): FormData {
  const form = new FormData();
  form.append("file", file);
  for (const [name, value] of Object.entries(fields)) if (value !== undefined) form.append(name, value);
  return form;
}

/** The remarks some answers carry in a header. */
const notesOf = (response: Response): string[] => JSON.parse(decodeURIComponent(response.headers.get("X-Ember-Notes") ?? "[]")) as string[];

async function importedWeather(path: string, options: RequestOptions): Promise<ImportedWeather> {
  const response = await request(path, options);
  return { atmosphere: (await response.json()) as Atmosphere, notes: notesOf(response) };
}

const id = encodeURIComponent;
const artifact = (run: string, path: string): string => `runs/${id(run)}/artifacts/${path.split("/").map(id).join("/")}`;

export const api = {
  meta: () => json<Meta>("meta"),
  schemas: () => json<Schemas>("schemas"),
  channels: () => json<Record<string, ChannelInfo>>("channels"),
  parameters: () => json<ParameterInfo[]>("parameters"),
  materials: () => json<Materials>("materials"),

  vehicles: {
    list: () => json<VehicleSummary[]>("vehicles"),
    get: (vehicle: string) => json<VehicleDocument>(`vehicles/${id(vehicle)}`),
    save: (vehicle: string, spec: VehicleSpec) => json<VehicleDocument>(`vehicles/${id(vehicle)}`, { method: "PUT", body: { spec } }),
    create: (spec: VehicleSpec, wanted?: string) => json<VehicleDocument>("vehicles", { method: "POST", body: { spec, id: wanted } }),
    remove: async (vehicle: string) => void (await request(`vehicles/${id(vehicle)}`, { method: "DELETE" })),
    /** `configuration`: one of the flight configurations an OpenRocket design lists in its report. */
    import: (file: File, configuration?: string) => json<VehicleImport>("vehicles/import", { method: "POST", body: upload(file, { configuration }) }),
    /** `notes`: what the format cannot represent, in sentences. */
    export: async (spec: VehicleSpec, format: ExportFormat): Promise<{ file: Blob; notes: string[] }> => {
      const response = await request("vehicles/export", { method: "POST", body: { spec, format } });
      return { file: await response.blob(), notes: notesOf(response) };
    },
    analyze: (spec: VehicleSpec, signal?: AbortSignal) => json<Analysis>("vehicles/analyze", { method: "POST", body: { spec }, signal }),
    mesh: (spec: VehicleSpec, signal?: AbortSignal) =>
      binary<{ components: MeshComponent[] }>("vehicles/mesh", { method: "POST", body: { spec }, signal }),
    /** How the CAD model of a stage was understood. */
    cad: (spec: VehicleSpec, stage: number) => json<CadReport>("vehicles/cad", { method: "POST", body: { spec, stage } }),
    aero: (body: AeroRequest, signal?: AbortSignal) => json<AeroResult>("vehicles/aero", { method: "POST", body, signal }),
  },

  missions: {
    list: () => json<MissionSummary[]>("missions"),
    get: (mission: string) => json<MissionDocument>(`missions/${id(mission)}`),
    save: (mission: string, spec: MissionSpec) => json<MissionDocument>(`missions/${id(mission)}`, { method: "PUT", body: { spec } }),
    create: (spec: MissionSpec) => json<MissionDocument>("missions", { method: "POST", body: { spec } }),
    remove: async (mission: string) => void (await request(`missions/${id(mission)}`, { method: "DELETE" })),
  },

  aero: {
    /** Every aero run with the coefficients it has found so far. */
    runs: () => json<AeroRun[]>("aero/runs"),
    databases: () => json<AeroDatabaseFile[]>("aero/databases"),
    /** Copies the database of a run to where vehicles can refer to it. */
    keep: (run: string) => json<AeroDatabaseFile>("aero/databases", { method: "POST", body: { run } }),
  },

  motors: {
    list: (filter: { q?: string; diameter?: number } = {}) => json<MotorSummary[]>(`motors${query(filter)}`),
    get: (motor: string) => json<MotorCurve>(`motors/${id(motor)}`),
    import: (file: File) => json<MotorSummary[]>("motors/import", { method: "POST", body: upload(file) }),
    /** The motor behind anything a mount can hold. */
    resolve: (motor: MotorRef) => json<MotorCurve>("motors/resolve", { method: "POST", body: { motor } }),
    simulate: (motor: GrainMotor, signal?: AbortSignal) => json<GrainMotorResult>("motors/simulate", { method: "POST", body: motor, signal }),
    searchOnline: (q: string) => json<MotorSummary[]>(`motors/online${query({ q })}`),
    download: (motor: string) => json<MotorSummary>(`motors/online/${id(motor)}`, { method: "POST" }),
  },

  environment: {
    profile: (environment: EnvironmentSpec, signal?: AbortSignal) =>
      json<AtmosphereProfile>("environment/profile", { method: "POST", body: { environment }, signal }),
    /** Forecast. `time` is local time at the place unless it says otherwise. */
    weather: (place: { latitude: number; longitude: number; time: string }) => importedWeather("environment/weather", { method: "POST", body: place }),
    /** `place`: where and when, for files that cover a region. */
    sounding: (file: File, place: { latitude?: string; longitude?: string; time?: string } = {}) =>
      importedWeather("environment/sounding", { method: "POST", body: upload(file, place) }),
  },

  runs: {
    list: (kind?: RunKind) => json<RunInfo[]>(`runs${query({ kind })}`),
    create: (kind: RunKind, config: object) => json<RunInfo>("runs", { method: "POST", body: { kind, config } }),
    get: (run: string) => json<RunDetail>(`runs/${id(run)}`),
    rename: (run: string, name: string) => json<RunInfo>(`runs/${id(run)}`, { method: "PATCH", body: { name } }),
    remove: async (run: string) => void (await request(`runs/${id(run)}`, { method: "DELETE" })),
    stop: async (run: string) => void (await request(`runs/${id(run)}/stop`, { method: "POST" })),
    metrics: (run: string, since = 0) => json<Rows<MetricsRow>>(`runs/${id(run)}/metrics${query({ since })}`),
    log: (run: string, since = 0) => json<Rows<LogRow>>(`runs/${id(run)}/log${query({ since })}`),
    /** Summaries of every flight of a batch, plus statistics. */
    flights: (run: string) => json<FlightBatch>(`runs/${id(run)}/flights`),
    flight: (run: string, n: number, channels?: string[]) =>
      binary<FlightHeader>(`runs/${id(run)}/flights/${n}${query({ channels: channels?.join(",") })}`),
    /** Channels of all saved flights at common instants, from launch to `end` or over the longest flight. */
    ensemble: (run: string, channels: string[], end?: number) =>
      binary<{ flights: number[] }>(`runs/${id(run)}/ensemble${query({ channels: channels.join(","), end })}`),
    snapshot: (run: string, iteration: number) => binary<Record<string, unknown>>(`runs/${id(run)}/snapshots/${iteration}`),
    flows: (run: string) => json<unknown[]>(`runs/${id(run)}/flow`),
    flow: (run: string, n: number) => binary<FlowHeader>(`runs/${id(run)}/flow/${n}`),
    /** Address of a file of the run, for a link or an image. */
    artifactUrl: (run: string, path: string) => `/api/${artifact(run, path)}`,
    artifactText: async (run: string, path: string) => (await request(artifact(run, path))).text(),
  },

  control: {
    analyze: (body: ControlRequest, signal?: AbortSignal) => json<Record<string, unknown>>("control/analyze", { method: "POST", body, signal }),
    gains: (body: ControlRequest, signal?: AbortSignal) => json<Record<string, unknown>>("control/gains", { method: "POST", body, signal }),
  },

  deploy: {
    export: (body: { run?: string; checkpoint?: string; target: DeployTarget; quantize?: boolean }) =>
      json<Record<string, unknown>>("deploy/export", { method: "POST", body }),
  },

  logs: {
    upload: (file: File) =>
      json<{ path: string; columns: string[]; preview: unknown; guesses: Record<string, string> }>("logs", { method: "POST", body: upload(file) }),
  },
};
