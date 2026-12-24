// @vitest-environment jsdom
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { api } from "../../api/client";
import type { RunDetail, RunInfo } from "../../api/types";
import { upsertRun, useRunsStore } from "../../state/runs";
import { untilFlown } from "./data";

const run = (status: RunInfo["status"]): RunInfo => ({ id: "hop", created: "2026-01-01", status, kind: "flight", name: "hop", progress: 0, summary: {} });
const tell = (status: RunInfo["status"]) => useRunsStore.setState((s) => ({ runs: upsertRun(s.runs, run(status)) }));

let loaded: string[];
let left: AbortController;
beforeEach(() => {
  vi.useFakeTimers();
  left = new AbortController();
  loaded = [];
  const answer = <T>(name: string, value: T) => async () => (loaded.push(name), value);
  vi.spyOn(api.runs, "get").mockImplementation(answer("details", { config: { vehicle: { stages: [] } } } as unknown as RunDetail));
  vi.spyOn(api.runs, "flight").mockImplementation(answer("flight", { header: {}, arrays: { time: new Float64Array(1) } } as never));
  vi.spyOn(api.vehicles, "mesh").mockImplementation(answer("mesh", { header: { components: [] }, arrays: {} } as never));
  vi.spyOn(api.vehicles, "analyze").mockImplementation(answer("analysis", {} as never));
  vi.spyOn(api, "channels").mockImplementation(answer("channels", {}));
  useRunsStore.setState({ runs: [] });
});
afterEach(() => vi.useRealTimers());

test("a quick flight is shown when everything about it is there", async () => {
  const done = vi.fn();
  void untilFlown("hop", left.signal).then(done);
  tell("running");
  await vi.advanceTimersByTimeAsync(300);
  expect(loaded.toSorted()).toEqual(["analysis", "channels", "details", "mesh"]);
  expect(done).not.toHaveBeenCalled();
  tell("done");
  await vi.advanceTimersByTimeAsync(0);
  expect(loaded).toContain("flight");
  expect(done).toHaveBeenCalled();
});

test("nobody waits long for one that takes its time", async () => {
  const done = vi.fn();
  void untilFlown("hop", left.signal).then(done);
  tell("running");
  await vi.advanceTimersByTimeAsync(1900);
  expect(done).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(200);
  expect(done).toHaveBeenCalled();
  expect(loaded).not.toContain("flight");
});

test("nothing is loaded for somebody who has gone", async () => {
  const done = vi.fn();
  void untilFlown("hop", left.signal).then(done);
  tell("running");
  left.abort();
  await vi.advanceTimersByTimeAsync(0);
  expect(done).toHaveBeenCalled();
  tell("done");
  await vi.advanceTimersByTimeAsync(0);
  expect(loaded).not.toContain("flight");
});

test("a flight that failed is shown as well, for its reasons", async () => {
  vi.spyOn(api.runs, "flight").mockRejectedValue(new Error("there is no flight 0"));
  tell("failed");
  await expect(untilFlown("hop", left.signal)).resolves.toBeUndefined();
});
