import { expect, test } from "vitest";
import type { VehicleSpec } from "../../api/specs";
import type { RunInfo } from "../../api/types";
import { nextSteps } from "./next";

const run = (kind: RunInfo["kind"], status: RunInfo["status"] = "done", name: string = kind): RunInfo => ({ id: `${kind}-${name}`, kind, name, status, created: "", progress: 1, summary: {} });
const vehicle = (gimbal: boolean, motors = 1) =>
  ({ name: "Atlas", stages: [{ parts: [], motors: Array.from({ length: motors }, () => ({ gimbal: gimbal ? {} : null })) }] }) as unknown as VehicleSpec;
const ids = (situation: Partial<Parameters<typeof nextSteps>[0]>) => nextSteps({ vehicle: vehicle(true), errors: [], runs: [], hasPage: () => true, ...situation }).map((s) => s.id);

test("a new vehicle is flown first, once it has a motor", () => {
  expect(ids({ vehicle: vehicle(true, 0) })).toEqual(["motor"]);
  expect(ids({})).toEqual(["fly"]);
});

test("problems come before suggestions", () => {
  expect(ids({ errors: [{ path: "name", message: "x" }], runs: [run("train", "failed")] }).slice(0, 2)).toEqual(["fix", "failed"]);
  expect(ids({ runs: [run("flight"), run("train", "failed")] })).not.toContain("failed"); // an old failure is history
});

test("the way from a flight to the flight computer", () => {
  const runs = [run("flight")];
  expect(ids({ runs })).toEqual(["tune", "train", "aero", "calibrate"]);
  runs.push(run("train"), run("tune"));
  expect(ids({ runs })).toContain("compare");
  runs.push(run("evaluate"));
  expect(ids({ runs })).toContain("deploy");
  expect(ids({ runs })).not.toContain("compare");
});

test("control is not suggested for a rocket that cannot steer", () => {
  expect(ids({ vehicle: vehicle(false), runs: [run("flight")] })).toEqual(["aero", "calibrate"]);
});

test("pages that do not exist are not suggested", () => {
  expect(ids({ runs: [run("flight"), run("train", "done", "a"), run("train", "done", "b"), run("train", "running")], hasPage: (p) => p === "runs" })).toEqual(["watch", "learning"]);
});
