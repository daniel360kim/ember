// @vitest-environment jsdom
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { VehicleSpec } from "../api/specs";
import { setIn } from "../lib/path";
import { useVehicle, vehicle } from "./vehicle";

const spec = { schema: "ember.vehicle/2", name: "Atlas", description: "", stages: [{ name: "" }] } as unknown as VehicleSpec;

let respond: (url: string, init: RequestInit) => Response;
const calls: string[] = [];
const state = () => useVehicle.getState();
const rename = (name: string, group?: string) => vehicle.edit(setIn(state().draft!, ["name"], name), group);

beforeEach(async () => {
  vi.useFakeTimers();
  calls.length = 0;
  respond = (url) => (url.endsWith("/analyze") ? Response.json({ length: 1 }) : Response.json({ id: "atlas", spec }));
  vi.stubGlobal("fetch", async (url: string, init: RequestInit = {}) => {
    calls.push(`${init.method} ${url}`);
    return respond(url, init);
  });
  await vehicle.open("atlas");
  await vi.runAllTimersAsync();
  calls.length = 0;
});

afterEach(() => {
  vehicle.close();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

test("undo and redo walk through edits and know the saved state", () => {
  rename("B");
  vi.advanceTimersByTime(2000);
  rename("C");
  expect(state().dirty).toBe(true);
  vehicle.undo();
  expect(state().draft!.name).toBe("B");
  vehicle.undo();
  expect(state().draft).toBe(state().saved);
  expect(state().dirty).toBe(false);
  vehicle.undo(); // nothing left
  vehicle.redo();
  vehicle.redo();
  expect(state().draft!.name).toBe("C");
  vehicle.undo();
  rename("D");
  expect(state().future).toEqual([]);
});

test("typing in one field is one undo step, a pause or another field starts a new one", () => {
  for (const name of ["A", "Ab", "Abc"]) rename(name, "name");
  expect(state().past).toHaveLength(1);
  vi.advanceTimersByTime(1000);
  rename("Abcd", "name");
  rename("Abcde", "description");
  expect(state().past).toHaveLength(3);
});

test("typing the old value back makes the draft clean", () => {
  rename("B");
  rename("Atlas");
  expect(state().dirty).toBe(false);
});

test("a burst of edits is analysed once, and failures go to their fields", async () => {
  rename("B");
  vi.advanceTimersByTime(100);
  rename("C");
  await vi.advanceTimersByTimeAsync(300);
  expect(calls).toEqual(["POST /api/vehicles/analyze"]);
  expect(state()).toMatchObject({ analysing: false, analysis: { length: 1 } });

  respond = () => Response.json({ detail: "invalid", errors: [{ path: "stages.0.body.0.length", message: "must be positive" }] }, { status: 422 });
  rename("D");
  await vi.advanceTimersByTimeAsync(300);
  expect(state().errors).toEqual([{ path: "stages.0.body.0.length", message: "must be positive" }]);
  expect(state().analysis).toEqual({ length: 1 }); // of the last valid draft
  expect(state().analysisError).toBeNull();
});

test("edits made during a slow analysis are analysed together, after it", async () => {
  const answers: (() => void)[] = [];
  vi.stubGlobal("fetch", (url: string, init: RequestInit) => {
    calls.push(url);
    const { spec: sent } = JSON.parse(init.body as string) as { spec: VehicleSpec };
    return new Promise<Response>((resolve) => answers.push(() => resolve(sent.name === "" ? Response.json({ detail: "no", errors: [{ path: "name", message: "no" }] }, { status: 422 }) : Response.json({ length: sent.name.length }))));
  });
  const answer = async () => {
    answers.shift()!();
    await vi.advanceTimersByTimeAsync(1);
  };
  rename("");
  await vi.advanceTimersByTimeAsync(300);
  for (const name of ["BB", "CCC"]) {
    rename(name);
    await vi.advanceTimersByTimeAsync(300);
  }
  expect(calls).toHaveLength(1);
  await answer();
  expect(state()).toMatchObject({ analysing: true, errors: [] }); // the empty name is history
  expect(calls).toHaveLength(2);
  await answer();
  expect(state()).toMatchObject({ analysing: false, analysis: { length: 3 }, analysed: { name: "CCC" } });
});

test("saving keeps edits made while the request was under way", async () => {
  respond = (_, init) => Response.json({ id: "atlas", ...JSON.parse(init.body as string) });
  rename("B");
  const saving = vehicle.save();
  rename("C");
  await saving;
  expect(state()).toMatchObject({ dirty: true, draft: { name: "C" }, saved: { name: "B" } });
  vehicle.undo();
  expect(state().dirty).toBe(false);
});

test("names filled in by the server replace the draft", async () => {
  rename("B");
  respond = (_, init) => {
    const body = JSON.parse(init.body as string) as { spec: VehicleSpec };
    return Response.json({ id: "atlas", spec: setIn(body.spec, ["stages", 0, "name"], "sustainer") });
  };
  await vehicle.save();
  expect(state().draft!.stages[0]!.name).toBe("sustainer");
  expect(state().dirty).toBe(false);
});

test("a refused save keeps the draft and reports the fields", async () => {
  rename("");
  respond = () => Response.json({ detail: "invalid", errors: [{ path: "name", message: "required" }] }, { status: 422 });
  await expect(vehicle.save()).rejects.toThrow("invalid");
  expect(state()).toMatchObject({ dirty: true, errors: [{ path: "name", message: "required" }] });
});

test("a document that was never saved is created", async () => {
  vehicle.start(spec);
  expect(state()).toMatchObject({ id: null, dirty: true });
  await vehicle.save();
  expect(calls).toContain("POST /api/vehicles");
  expect(state()).toMatchObject({ id: "atlas", dirty: false });
});
