// @vitest-environment jsdom
import { afterEach, expect, test, vi } from "vitest";
import type { RunInfo } from "../api/types";
import { MetricsTable } from "./metrics";
import { appendRows, connectRuns, hasEnded, onRunFinished, refreshRuns, upsertRun, useRunsStore } from "./runs";

const run = (id: string, created: string, status: RunInfo["status"] = "done"): RunInfo => ({
  id, created, status, kind: "train", name: id, progress: 1, summary: {},
});

test("upsertRun keeps newest first and other runs untouched", () => {
  const a = run("a", "2026-01-03");
  const c = run("c", "2026-01-01");
  const list = upsertRun([a, c], run("b", "2026-01-02"));
  expect(list.map((r) => r.id)).toEqual(["a", "b", "c"]);
  const updated = upsertRun(list, { ...c, name: "renamed" });
  expect(updated[2]!.name).toBe("renamed");
  expect(updated[0]).toBe(a);
  expect(upsertRun(list, run("z", "2025-01-01")).at(-1)!.id).toBe("z");
});

test("appendRows drops what is known and reports holes", () => {
  expect(appendRows([1, 2], { rows: [3, 4], next: 4 })).toEqual([1, 2, 3, 4]);
  expect(appendRows([1, 2, 3], { rows: [2, 3, 4], next: 4 })).toEqual([1, 2, 3, 4]);
  const have = [1, 2];
  expect(appendRows(have, { rows: [1, 2], next: 2 })).toBe(have);
  expect(appendRows([1], { rows: [4], next: 4 })).toBeNull();
});

test("MetricsTable tolerates rows with different keys", () => {
  const table = new MetricsTable([{ iteration: 0, loss: 2 }, { iteration: 1, loss: null, eval_success: 0.5, note: "x" }, { iteration: 2, loss: 1 }]);
  expect(table.keys).toEqual(["iteration", "loss", "eval_success"]);
  expect(table.measures).toEqual(["loss", "eval_success"]);
  expect(table.column("loss")).toEqual([2, null, 1]);
  expect(table.last("eval_success")).toBe(0.5);
  expect(table.last("missing")).toBeNull();
  expect(table.points("iteration", "eval_success")).toEqual({ x: [1], y: [0.5] });
});

class Socket {
  static last: Socket;
  readyState = 1;
  onopen?: () => void;
  onmessage?: (m: { data: string }) => void;
  onclose?: () => void;
  constructor() {
    Socket.last = this;
  }
  send() {}
  close() {}
  push(event: object) {
    this.onmessage!({ data: JSON.stringify(event) });
  }
}

afterEach(() => vi.unstubAllGlobals());

test("a live run fills holes, and its end is announced once", async () => {
  const file = [0, 1, 2, 3, 4].map((iteration) => ({ iteration }));
  const info = run("r", "2026-01-01", "running");
  const fetched: string[] = [];
  vi.stubGlobal("WebSocket", Socket);
  vi.stubGlobal("fetch", async (url: string) => {
    fetched.push(url);
    const since = Number(new URL(url, "http://x").searchParams.get("since"));
    if (url.includes("/metrics")) return Response.json({ rows: file.slice(since), next: file.length });
    if (url.includes("/log")) return Response.json({ rows: [], next: 0 });
    if (url.endsWith("/runs")) return Response.json([info]);
    return Response.json({ info, config: {}, checkpoints: [], snapshots: [], artifacts: [] });
  });
  const finished: string[] = [];
  const stopListening = onRunFinished((r) => finished.push(r.id));
  const disconnect = connectRuns();
  Socket.last.onopen!();
  await vi.waitFor(() => expect(useRunsStore.getState().loaded).toBe(true));

  // Pretend the first two rows are on screen, then lose rows 2 and 3.
  useRunsStore.setState({ streams: { r: { metrics: file.slice(0, 2), log: [], snapshots: [], loaded: true } } });
  Socket.last.push({ type: "metrics", id: "r", rows: [{ iteration: 4 }], next: 5 });
  await vi.waitFor(() => expect(useRunsStore.getState().streams.r!.metrics).toHaveLength(5));
  expect(fetched).toContain("/api/runs/r/metrics?since=2");

  Socket.last.push({ type: "run", info: { ...info, status: "done" } });
  Socket.last.push({ type: "run", info: { ...info, status: "done", name: "again" } });
  expect(finished).toEqual(["r"]);
  Socket.last.push({ type: "removed", id: "r" });
  expect(useRunsStore.getState().runs).toEqual([]);
  expect(useRunsStore.getState().streams).toEqual({});
  stopListening();
  disconnect();
});

test("the end of a run is no news as long as somebody waits for it", async () => {
  const runs = ["seen", "missed", "left", "left before"].map((id) => run(id, "2026-01-01", "running"));
  vi.stubGlobal("WebSocket", Socket);
  vi.stubGlobal("fetch", async () => Response.json({}, { status: 501 }));
  useRunsStore.setState({ runs });
  const finished: string[] = [];
  const stopListening = onRunFinished((r) => finished.push(r.id));
  const disconnect = connectRuns();
  const here = new AbortController();
  const gone = new AbortController();
  const waits = [hasEnded("seen", 60_000, here.signal), hasEnded("missed", 0, here.signal), hasEnded("left", 60_000, gone.signal)];
  gone.abort();
  waits.push(hasEnded("left before", 60_000, gone.signal));
  await expect(Promise.all(waits.slice(1))).resolves.toEqual([false, false, false]);
  for (const info of runs) Socket.last.push({ type: "run", info: { ...info, status: "done" } });
  await expect(waits[0]).resolves.toBe(true);
  expect(finished).toEqual(["missed", "left", "left before"]);
  stopListening();
  disconnect();
});

test("a list that live updates have overtaken does not undo them", async () => {
  const listed = [run("new", "2026-01-04", "queued"), run("ends", "2026-01-03", "running"), run("goes", "2026-01-02"), run("stays", "2026-01-01")];
  let answer = (_: Response) => {};
  vi.stubGlobal("WebSocket", Socket);
  vi.stubGlobal("fetch", () => new Promise<Response>((resolve) => (answer = resolve)));
  useRunsStore.setState({ runs: listed.slice(1) });
  const disconnect = connectRuns();
  const refreshed = refreshRuns();
  Socket.last.push({ type: "run", info: run("ends", "2026-01-03", "done") });
  Socket.last.push({ type: "removed", id: "goes" });
  answer(Response.json(listed));
  await refreshed;
  expect(useRunsStore.getState().runs.map((r) => `${r.id} ${r.status}`)).toEqual(["new queued", "ends done", "stays done"]);
  disconnect();
});
