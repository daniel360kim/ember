import type { IncomingMessage, ServerResponse } from "node:http";
import type { Duplex } from "node:stream";
import { WebSocketServer, type WebSocket } from "ws";
import type { EnvironmentSpec, GrainMotor, MotorMount, VehicleSpec } from "../src/api/specs";
import type { LiveEvent, MetricsRow, RunInfo } from "../src/api/types";
import { databases, describe, flow, iterate, keep, sweep } from "./aero";
import { encodeEmb1 } from "./emb1";
import channels from "./fixtures/channels.json";
import materials from "./fixtures/materials.json";
import parameters from "./fixtures/parameters.json";
import schemas from "./fixtures/schemas.json";
import { simulateFlight, simulateSnapshot } from "./flight";
import { batchOf, dropMission, ensembleOf, findMission, flightsOf, flownMission, keepMission, listMissions, previewOf, profile } from "./fly";
import { findMotor, fire, MOTORS } from "./motors";
import { random } from "./random";
import { addRun, runs, say, trainingRow, type MockRun } from "./runs";
import { analyze, completeVehicle, meshOf, VEHICLES } from "./vehicles";

/**
 * Enough of the Studio API to work on the pages without Python: the real schemas, invented
 * numbers. Everything lives in memory. Endpoints that are missing here answer 501.
 */

class HttpError extends Error {
  readonly status: number;
  readonly errors: { path: string; message: string }[] | undefined;
  constructor(status: number, detail: string, errors?: { path: string; message: string }[]) {
    super(detail);
    this.status = status;
    this.errors = errors;
  }
}

type Body = {
  motor?: MotorMount["motor"];
  spec?: object; id?: string; name?: string; kind?: RunInfo["kind"]; config?: Record<string, unknown>;
  machs?: number[]; alphas_deg?: number[]; altitude?: number; power_on?: boolean; run?: string; environment?: EnvironmentSpec;
};
type Handler = (args: string[], query: URLSearchParams, body: Body) => unknown;

const modified = new Map(Object.keys(VEHICLES).map((id) => [id, new Date(Date.now() - 86400_000).toISOString()]));

function vehicle(id: string) {
  const spec = VEHICLES[id];
  if (!spec) throw new HttpError(404, `There is no vehicle ${id}`);
  return spec;
}

function missing(detail: string): never {
  throw new HttpError(422, detail);
}

function run(id: string): MockRun {
  const found = runs.get(id);
  if (!found) throw new HttpError(404, `There is no run ${id}`);
  return found;
}

/** A taste of server-side validation, so that error display can be worked on. */
function check(body: Body) {
  const spec = completeVehicle(body.spec ?? {});
  const errors: { path: string; message: string }[] = [];
  if (!spec.name) errors.push({ path: "name", message: "A vehicle needs a name" });
  spec.stages.forEach((stage, i) => {
    if (stage.body.length === 0 && !stage.cad) errors.push({ path: `stages.${i}`, message: `stage '${stage.name}' needs either 'body' components or a 'cad' model` });
    for (const list of ["body", "parts"] as const) {
      stage[list].forEach((part, k) => {
        for (const [key, value] of Object.entries(part)) {
          if (!["length", "diameter", "thickness", "mass", "frontal_area"].includes(key) || Number(value) > 0) continue;
          errors.push({ path: `stages.${i}.${list}.${k}.${key}`, message: value === null ? "Input should be a valid number" : "Input should be greater than 0" });
        }
      });
    }
  });
  if (errors.length) throw new HttpError(422, "The vehicle is not valid", errors);
  return spec;
}

const since = (query: URLSearchParams) => Number(query.get("since") ?? 0);
const slice = <T>(rows: T[], from: number) => ({ rows: rows.slice(from), next: rows.length });
const slug = (name: string) => name.toLowerCase().replace(/[^a-z0-9]+/g, "-");

function mission(id: string) {
  const found = findMission(id);
  if (!found) throw new HttpError(404, `There is no mission ${id}`);
  return found;
}

/** Flights of a run that are over. */
const flown = (r: MockRun) => flightsOf(r.info.id, r.config.vehicle as VehicleSpec, Math.max(1, Math.floor(r.info.progress * Number(r.config.flights ?? 1))));

const routes: [string, string, Handler][] = [
  ["GET", "meta", () => ({ version: "2.0.0", torch: "2.6.0", devices: ["cpu"], workspace: "/home/me/rockets", runs: "/home/me/rockets/runs", tools: { cad: true, gmsh: false, su2: false, compiler: true, onnx: true, gymnasium: true } })],
  ["GET", "schemas", () => schemas],
  ["GET", "channels", () => channels],
  ["GET", "parameters", () => parameters],
  ["GET", "materials", () => materials],

  ["GET", "vehicles", () =>
    Object.entries(VEHICLES).map(([id, spec]) => {
      const { length, diameter, mass } = analyze(spec);
      return { id, name: spec.name, description: spec.description, modified: modified.get(id), length, diameter, mass: mass.total };
    })],
  ["POST", "vehicles", (_, __, body) => {
    const spec = check(body);
    const base = body.id ?? slug(spec.name);
    let id = base;
    for (let k = 2; VEHICLES[id]; k++) id = `${base}-${k}`;
    VEHICLES[id] = spec;
    modified.set(id, new Date().toISOString());
    return { id, spec };
  }],
  ["POST", "vehicles/analyze", (_, __, body) => analyze(check(body))],
  ["POST", "vehicles/mesh", (_, __, body) => {
    const { components, meshes } = meshOf(check(body));
    const arrays = meshes.flatMap(({ v, f }, i) => [[`v${i}`, [Float32Array.from(v), [v.length / 3, 3]]], [`f${i}`, [Int32Array.from(f), [f.length / 3, 3]]]] as const);
    return encodeEmb1({ components }, Object.fromEntries(arrays) as Parameters<typeof encodeEmb1>[1]);
  }],
  ["POST", "vehicles/aero", (_, __, body) => sweep(check(body), body.machs!, body.alphas_deg!, body.altitude ?? 0, body.power_on ?? false)],
  // Whatever the file, it is the same OpenRocket design.
  ["POST", "vehicles/import", () => ({
    spec: { ...vehicle("pathfinder"), name: "Imported" }, warnings: ["2 stored simulations with launch conditions and results not imported"],
    report: { source: { format: "OpenRocket", creator: "OpenRocket 24.12" }, configuration: "[F15-6]", configurations: ["[F15-6]", "[E16-4]"] },
  })],
  ["POST", "vehicles/export", (_, __, body) => Buffer.from(JSON.stringify(check(body), null, 2))], // JSON is YAML
  ["GET", "vehicles/*", ([id]) => ({ id, spec: vehicle(id!) })],
  ["PUT", "vehicles/*", ([id], _, body) => {
    vehicle(id!);
    modified.set(id!, new Date().toISOString());
    return { id, spec: (VEHICLES[id!] = check(body)) };
  }],
  ["DELETE", "vehicles/*", ([id]) => {
    vehicle(id!);
    delete VEHICLES[id!];
    return null;
  }],

  ["GET", "motors", () => MOTORS.map(({ time: _, thrust: __, mass: ___, ...summary }) => summary)],
  ["GET", "motors/online", (_, query) => MOTORS.filter((m) => m.id.toLowerCase().includes(query.get("q")!.toLowerCase()))],
  ["POST", "motors/resolve", (_, __, body) => findMotor(body.motor!) ?? missing(`no motor named '${String(body.motor)}'; close matches are Estes F15`)],
  ["POST", "motors/simulate", (_, __, body) => fire(body as unknown as GrainMotor)],

  ["GET", "missions", () => listMissions()],
  ["POST", "missions", (_, __, body) => keepMission(slug((body.spec as { name: string }).name), body.spec!)],
  ["GET", "missions/*", ([id]) => mission(id!)],
  ["PUT", "missions/*", ([id], _, body) => keepMission(mission(id!).id, body.spec!)],
  ["DELETE", "missions/*", ([id]) => (dropMission(mission(id!).id), null)],
  ["POST", "environment/profile", (_, __, body) => profile(body.environment!)],
  ["POST", "preview", (_, __, body) => {
    const { time, data: { position, speed, tilt }, ...header } = previewOf(body);
    return encodeEmb1({ ...header, warnings: [], channels: ["position", "speed", "tilt"] }, { time, position: position!, speed: speed!, tilt: tilt! });
  }],

  ["GET", "aero/runs", () => [...runs.values()].filter((r) => r.info.kind === "aero").map(describe)],
  ["GET", "aero/databases", () => [...databases.values()]],
  ["POST", "aero/databases", (_, __, body) => keep(run(body.run!))],
  ["GET", "runs/*/flow/*", ([id, n]) => flow(run(id!), Number(n))],

  ["GET", "runs", (_, query) => [...runs.values()].map((r) => r.info).filter((i) => !query.get("kind") || i.kind === query.get("kind")).sort((a, b) => b.created.localeCompare(a.created))],
  ["POST", "runs", (_, __, body) => {
    const config = body.kind === "flight" ? { ...flownMission(body.config!) } : body.config!;
    const r = addRun(body.kind!, String(config.name ?? body.kind), config, { status: "running", progress: 0 });
    broadcast({ type: "run", info: r.info });
    return r.info;
  }],
  ["GET", "runs/*", ([id]) => {
    const { info, config, checkpoints, snapshots, artifacts } = run(id!);
    return { info, config, checkpoints, snapshots, artifacts: Object.keys(artifacts) };
  }],
  ["PATCH", "runs/*", ([id], _, body) => change(run(id!), { name: body.name! })],
  ["DELETE", "runs/*", ([id]) => {
    if (["queued", "running", "stopping"].includes(run(id!).info.status)) throw new HttpError(409, "The run is still running; stop it first");
    runs.delete(id!);
    broadcast({ type: "removed", id: id! });
    return null;
  }],
  ["POST", "runs/*/stop", ([id]) => change(run(id!), run(id!).info.status === "stopping" ? { status: "stopped", ended: new Date().toISOString() } : { status: "stopping" })],
  ["GET", "runs/*/metrics", ([id], query) => slice(run(id!).metrics, since(query))],
  ["GET", "runs/*/log", ([id], query) => slice(run(id!).log, since(query))],
  ["GET", "runs/*/flights", ([id]) => batchOf(flown(run(id!)))],
  ["GET", "runs/*/ensemble", ([id], query) => {
    const end = query.get("end");
    const { header, arrays } = ensembleOf(flown(run(id!)), query.get("channels")!.split(","), Number(query.get("points") ?? 200), end ? Number(end) : undefined);
    return encodeEmb1(header, arrays);
  }],
  ["GET", "runs/*/flights/*", ([id, n]) => {
    const { time, data, ...header } = simulateFlight(analyze(run(id!).config.vehicle as VehicleSpec), Number(n));
    return encodeEmb1({ ...header, warnings: [], channels: Object.keys(data) }, { time, ...data });
  }],
  ["GET", "runs/*/snapshots/*", ([id, iteration]) => {
    const last = run(id!).snapshots.at(-1) ?? 1;
    const { header, arrays } = simulateSnapshot(Number(iteration), Math.min(1, (1.6 * Number(iteration)) / Math.max(last, 60)));
    return encodeEmb1(header, arrays);
  }],
  ["GET", "runs/*/artifacts/**", ([id, path]) => {
    const text = run(id!).artifacts[path!];
    if (text === undefined) throw new HttpError(404, `The run has no file ${path}`);
    return Buffer.from(text);
  }],
];

function match(pattern: string, path: string): string[] | null {
  const expression = pattern.split("/").map((p) => (p === "**" ? "(.+)" : p === "*" ? "([^/]+)" : p)).join("/");
  return new RegExp(`^${expression}$`).exec(path)?.slice(1).map(decodeURIComponent) ?? null;
}

async function readBody(request: IncomingMessage): Promise<Body> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  const text = Buffer.concat(chunks).toString();
  return text && request.headers["content-type"]?.includes("json") ? (JSON.parse(text) as Body) : {}; // uploads are not looked at
}

export async function handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
  const url = new URL(request.url!, "http://mock");
  const path = url.pathname.replace(/^\//, "");
  const send = (status: number, type: string, body: string | Uint8Array) => {
    response.writeHead(status, { "Content-Type": type });
    response.end(body);
  };
  try {
    for (const [method, pattern, handler] of routes) {
      const args = method === request.method ? match(pattern, path) : null;
      if (!args) continue;
      const result = handler(args, url.searchParams, await readBody(request));
      if (Buffer.isBuffer(result)) send(200, "text/plain; charset=utf-8", result);
      else if (result instanceof Uint8Array) send(200, "application/x-ember", result);
      else send(200, "application/json", JSON.stringify(result));
      return;
    }
    throw new HttpError(501, `The mock server does not implement ${request.method} /api/${path}`);
  } catch (error) {
    const { status = 500, message, errors } = error as HttpError;
    send(status, "application/json", JSON.stringify({ detail: message, errors }));
  }
}

// --- live updates --------------------------------------------------------------------------------

const sockets = new WebSocketServer({ noServer: true });
const subscriptions = new Map<WebSocket, Set<string>>();

export function upgrade(request: IncomingMessage, socket: Duplex, head: Buffer): void {
  sockets.handleUpgrade(request, socket, head, (client) => {
    subscriptions.set(client, new Set());
    client.on("message", (data) => subscriptions.set(client, new Set((JSON.parse(String(data)) as { subscribe: string[] }).subscribe)));
    client.on("close", () => subscriptions.delete(client));
  });
}

function broadcast(event: LiveEvent): void {
  const everyone = event.type === "run" || event.type === "removed";
  for (const [client, ids] of subscriptions) if (everyone || ids.has(event.id)) client.send(JSON.stringify(event));
}

function change(r: MockRun, fields: Partial<RunInfo>): RunInfo {
  Object.assign(r.info, fields, { updated: new Date().toISOString() });
  broadcast({ type: "run", info: r.info });
  return r.info;
}

/** Records a step of a running job, the last one of which ends it. */
function advance(r: MockRun, { row, total, text, summary }: { row: MetricsRow; total: number; text: string; summary: RunInfo["summary"] }): void {
  r.metrics.push({ ...row, wall_time: (Date.now() - Date.parse(r.info.started!)) / 1000 });
  broadcast({ type: "metrics", id: r.info.id, rows: r.metrics.slice(-1), next: r.metrics.length });
  const done = r.metrics.length >= total;
  change(r, { progress: r.metrics.length / total, progress_text: text, ...(done && { status: "done", ended: new Date().toISOString(), summary }) });
}

/** A flight takes two steps, a batch ten. */
function fly(r: MockRun): void {
  const flights = Number(r.config.flights);
  const progress = Math.min(1, r.info.progress + (flights > 1 ? 0.1 : 0.5));
  change(r, { progress, progress_text: flights > 1 ? `flight ${Math.floor(progress * flights)} of ${flights}` : "falling" });
  if (progress < 1) return;
  const batch = batchOf(flown(r));
  const { parameters: _, ...nominal } = batch.flights[0]!;
  change(r, { status: "done", ended: new Date().toISOString(), summary: { flights, ...nominal, ...(flights > 1 && { success_rate: batch.statistics.success_rate }) } });
}

/** Moves every running job on by one step. */
function tick(): void {
  for (const r of runs.values()) {
    if (r.info.status === "stopping") {
      say(r, "Stopped on request");
      broadcast({ type: "log", id: r.info.id, rows: r.log.slice(-1), next: r.log.length });
      change(r, { status: "stopped", ended: new Date().toISOString(), summary: { iterations: r.metrics.length } });
      continue;
    }
    if (r.info.status !== "running") continue;
    if (r.info.kind === "aero") {
      advance(r, iterate(r));
      continue;
    }
    if (r.info.kind === "flight") {
      fly(r);
      continue;
    }
    const total = Number(r.config.iterations ?? 60);
    const i = r.metrics.length;
    const row = trainingRow(i, total / 5, random(i + 1));
    if (i % 10 === 0) {
      say(r, `Iteration ${i}: success ${((row.eval_success as number) * 100).toFixed(0)} %, tilt ${(row.eval_tilt_rms_deg as number).toFixed(1)} deg`);
      broadcast({ type: "log", id: r.info.id, rows: r.log.slice(-1), next: r.log.length });
      r.snapshots.push(i);
      r.checkpoints = ["last.pt"];
      broadcast({ type: "snapshot", id: r.info.id, iteration: i });
    }
    advance(r, { row, total, text: `iteration ${i + 1} of ${total}`, summary: { success_rate: 0.97 } });
  }
}

setInterval(tick, 700).unref();
