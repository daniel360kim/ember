import { expect, test } from "vitest";
import parameters from "../../../../mock/fixtures/parameters.json";
import schemas from "../../../../mock/fixtures/schemas.json";
import type { EvaluationSpec } from "../../../api/specs";
import type { ControllerSpec, JsonSchema, ParameterInfo, RunInfo } from "../../../api/types";
import { emptyValue, fits, modelShape } from "../../../form/schema";
import { conditionsOf, FIRST_CONDITIONS } from "../conditions";
import type { Design } from "../page";
import { compareConfig, comparisonName, contendersOf, entrantsFor, FIRST_COMPARISON, PRESENT_ENTRANT, repeated, usualChoice } from "./entrants";

const { mission, evaluate } = schemas as unknown as Record<string, JsonSchema>;
const known = parameters as unknown as ParameterInfo[];
const pid = emptyValue(modelShape(mission!, "PidSpec")) as ControllerSpec;
const design: Design = { controller: pid, estimator: { type: "mahony", rate: null } };
const saved = (id: string, controller: ControllerSpec) => ({ id, name: id, controller, estimator: design.estimator });
const training = (id: string, status: RunInfo["status"]) => ({ id, name: `Training ${id}`, kind: "train", status, summary: {} }) as unknown as RunInfo;

test("everybody who could take part, without trainings that have nothing to fly", () => {
  const groups = entrantsFor(mission!, design, [saved("soft", { ...pid, kp: 0.5 } as ControllerSpec)], [training("a", "running"), training("b", "failed"), training("c", "queued"), training("d", "done")]);
  const ids = groups.flatMap((g) => g.entrants.map((e) => e.id));
  expect(ids).toEqual([PRESENT_ENTRANT, "file:soft", "run:a", "run:d", "standard:pid", "standard:pid-scheduled", "standard:lqr", "standard:indi", "standard:mpc", "standard:firmware"]);
  const scheduled = groups.flatMap((g) => g.entrants).find((e) => e.id === "standard:pid-scheduled")!;
  expect(scheduled.controller).toMatchObject({ type: "pid", schedule: "authority" });
});

test("the present controller meets the kept ones that differ, or else an LQR", () => {
  const choice = (files: ReturnType<typeof saved>[]) => usualChoice(entrantsFor(mission!, design, files, []), design);
  expect(choice([])).toEqual([PRESENT_ENTRANT, "standard:lqr"]);
  expect(choice([saved("same", { ...pid })])).toEqual([PRESENT_ENTRANT, "standard:lqr"]);
  expect(choice([saved("same", { ...pid }), saved("soft", { ...pid, kp: 0.5 } as ControllerSpec)])).toEqual([PRESENT_ENTRANT, "file:soft"]);
});

test("results go by name, so names are made unique", () => {
  const twice = [saved("PID", pid), saved("PID", pid), saved("PID", pid)].map((s) => ({ ...s, about: "" }));
  expect(contendersOf(twice).map((c) => c.name)).toEqual(["PID", "PID (2)", "PID (3)"]);
});

test("the job has every field of its specification", () => {
  const chosen = entrantsFor(mission!, design, [], [training("a", "done")]).flatMap((g) => g.entrants);
  const config = compareConfig(FIRST_COMPARISON, chosen, design, FIRST_CONDITIONS, evaluate!, known);
  const shape = modelShape(evaluate!, "EvaluationSpec");
  if (shape.kind !== "object") throw new Error("the specification is an object");
  for (const [name, value] of Object.entries(config)) expect(fits(shape.fields.find((f) => f.name === name)!.shape, value), name).toBe(true);
  expect(config.name).toBe(comparisonName(chosen));
});

test("names a comparison after who takes part", () => {
  const some = ["PID", "LQR", "INDI", "MPC"].map((name) => ({ id: name, name, about: "", controller: pid, estimator: null }));
  expect(comparisonName(some.slice(0, 2))).toBe("PID against LQR");
  expect(comparisonName(some)).toBe("PID against LQR and 2 more");
});

test("an earlier comparison can be set up again as it was, whatever is on the page now", () => {
  const settings = { ...FIRST_COMPARISON, flights: 320, tiltDeg: 5, lostDeg: 30 };
  const conditions = { ...FIRST_CONDITIONS, wind: 6, turbulence: 0, rod: 2.4 };
  const chosen = entrantsFor(mission!, design, [saved("soft", { ...pid, kp: 0.5 } as ControllerSpec)], []).flatMap((g) => g.entrants).slice(0, 3);
  const first = compareConfig(settings, chosen, design, conditions, evaluate!, known) as EvaluationSpec;
  const again = repeated(first);
  const other: Design = { controller: { ...pid, kp: 2 } as ControllerSpec, estimator: { type: "truth", rate: null } };
  const offered = entrantsFor(mission!, other, [], [], again.again).flatMap((g) => g.entrants);
  const second = compareConfig(again, offered.filter((e) => again.chosen!.includes(e.id)), other, conditionsOf(first), evaluate!, known);
  expect(second.contenders.map(({ name, controller }) => ({ name, controller }))).toEqual(first.contenders.map(({ name, controller }) => ({ name, controller })));
  expect(second.contenders.every((c) => c.estimator?.type === "mahony")).toBe(true);
  expect([second.flights, second.initial_tilt_deg, second.max_tilt_deg, second.environment, second.launch, second.dispersions]).toEqual([320, 5, 30, first.environment, first.launch, first.dispersions]);
});
