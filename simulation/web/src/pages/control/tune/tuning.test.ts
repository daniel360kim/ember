import { expect, test } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import type { ControllerSpec, JsonSchema } from "../../../api/types";
import { CONTROLLERS } from "../../../domain/controllers";
import { emptyValue, fits, modelShape } from "../../../form/schema";
import type { Against } from "../compare/ranking";
import { FIRST_CONDITIONS } from "../conditions";
import type { Design } from "../page";
import { atTheEdge, comparisonRows, FIRST_TUNING, outcomeText, TUNED, tuneConfig, tunedFields, tuneSummary, tuningProblem, type TuneSummary } from "./tuning";

const schema = (schemas as unknown as Record<string, JsonSchema>).tune!;
const controllerOf = (type: ControllerSpec["type"], changes: object = {}) => ({ ...(emptyValue(modelShape(schema, CONTROLLERS[type].model)) as object), ...changes }) as ControllerSpec;
const fieldsOf = (controller: ControllerSpec, bounds = {}) => tunedFields(schema, CONTROLLERS[controller.type].model, controller, bounds);
const design = (controller: ControllerSpec): Design => ({ controller, estimator: { type: "mahony", rate: null } });

test("ranges follow the present gains until somebody sets them", () => {
  const [kp, ki, kd] = fieldsOf(controllerOf("pid", { kp: 0.8, ki: 0, kd: 0.15 }), { kd: { on: true, low: 0.1, high: 0.2 } });
  expect(kp).toMatchObject({ name: "kp", on: true, low: 0.1, high: 6.4 });
  expect(ki!.on).toBe(false); // switched off by hand, so it stays off
  expect(kd).toMatchObject({ low: 0.1, high: 0.2, value: 0.15 });
});

test("every gain that is offered exists in the specification", () => {
  for (const [type, names] of Object.entries(TUNED)) expect(fieldsOf(controllerOf(type as ControllerSpec["type"])).map((f) => f.name)).toEqual(names);
});

test("says why a search cannot start", () => {
  const pid = controllerOf("pid");
  const problem = (controller: ControllerSpec, bounds = {}, method: "cma" | "gradient" = "cma") => tuningProblem(fieldsOf(controller, bounds), { ...FIRST_TUNING, method }, controller);
  expect(problem(pid)).toBeNull();
  expect(problem(pid, { kp: { on: true, low: 2, high: 1 } })).toMatch(/lower limit/);
  expect(problem(pid, Object.fromEntries(["kp", "ki", "kd"].map((k) => [k, { on: false, low: 1, high: 2 }])))).toMatch(/at least one/);
  expect(problem(controllerOf("lqr"), {}, "gradient")).toMatch(/Only a PID/);
  expect(problem(controllerOf("policy"))).toMatch(/train it further/);
});

test("the job has every field of its specification, and only the ticked gains", () => {
  const pid = controllerOf("pid");
  const config = tuneConfig(FIRST_TUNING, fieldsOf(pid, { ki: { on: false, low: 0.1, high: 1 } }), design(pid), FIRST_CONDITIONS, schema);
  expect(Object.keys(config.bounds)).toEqual(["kp", "kd"]);
  expect(config.environment).toMatchObject({ wind: { model: "power_law", speed: 2.5 }, turbulence: { model: "dryden", intensity: 0.15 } });
  expect(config.dispersions).toBeNull(); // for the server, which knows the shape of the rocket, to fill in
  expect(config.launch).toMatchObject({ mode: "rail", rail_length: 1.8, elevation_deg: 90 });
  expect(tuneConfig(FIRST_TUNING, fieldsOf(pid), design(pid), { ...FIRST_CONDITIONS, rod: null }, schema).launch.mode).toBe("pad");
  const shape = modelShape(schema, "TuneSpec");
  if (shape.kind !== "object") throw new Error("the specification is an object");
  for (const [name, value] of Object.entries(config)) expect(fits(shape.fields.find((f) => f.name === name)!.shape, value), name).toBe(true);
});

// --- results --------------------------------------------------------------------------------------------------

const summary = (after: Record<string, number>, stable = [0.96, 0.96]): TuneSummary => ({
  controller: controllerOf("pid"), gains: { kp: { before: 0.8, after: 0.5, low: 0.1, high: 6.4 } }, objective: { before: 4, after: 1 }, held_within_deg: 45,
  contenders: { before: { held_rate: 0.965, tilt_rms_deg: 2.8, tilt_rms_p95_deg: 16, gimbal_speed_deg_s: 42 }, after: { tilt_rms_deg: 3, tilt_rms_p95_deg: 7, gimbal_speed_deg_s: 7, ...after } },
  margins: { before: { stable_share: stable[0]!, gain_margin_db: 1.3 }, after: { stable_share: stable[1]!, gain_margin_db: 3.6 } },
});
const versus = (chance: number, tilt: [number, number, number], betterShare = 0.5): Against => ({
  other: "before", onlyThis: 6, onlyOther: 3, both: 190, chance, angle: "tilt", difference: () => ({ mean: tilt[0], low: tilt[1], high: tilt[2], betterShare }),
});

test("a few more flights held may be luck", () => {
  const luck = outcomeText(summary({ held_rate: 0.98 }), versus(0.5, [0.1, -0.2, 0.4]));
  expect(luck).toMatchObject({ tone: "neutral", title: "New gains, about as good as the old ones" });
  expect(luck.text).toBe("The new gains hold 98 % of the flights, the old ones 96.5 %, which could be chance. Where both hold, the tilt is about the same.");
  expect(outcomeText(summary({ held_rate: 0.98 }), versus(0.5, [-0.9, -1.2, -0.6]))).toMatchObject({ tone: "ok", title: "Better gains found" });
  expect(outcomeText(summary({ held_rate: 0.9 }), versus(0.5, [0.9, 0.6, 1.2]))).toMatchObject({ tone: "warn", title: "The old gains are better" });
  expect(outcomeText(summary({ held_rate: 1 }), versus(0.01, [0.9, 0.6, 1.2])).title).toBe("Better gains found");
});

test("a loop that got weaker is mentioned, whatever the flights say", () => {
  expect(outcomeText(summary({ held_rate: 0.98 }, [0.96, 0.92]), versus(0.5, [-0.9, -1.2, -0.6])).text).toContain("unstable for longer, though: 8 % of the burn instead of 4 %");
});

test("older searches called the share of flights held a rate of success", () => {
  const { controller, gains, objective, margins } = summary({});
  const old = tuneSummary({ controller, gains, objective, margins, contenders: { before: { success_rate: 0.9 }, after: { success_rate: 0.95 } } })!;
  expect([old.held_within_deg, old.contenders.before!.held_rate, old.contenders.after!.held_rate]).toEqual([45, 0.9, 0.95]);
});

test("a search that was stopped or found nothing says so", () => {
  expect(outcomeText({ ...summary({}), contenders: {} }, null).title).toBe("New gains, not tested");
  expect(outcomeText({ ...summary({}), gains: { kp: { before: 0.8, after: 0.8, low: 0.1, high: 6.4 } } }, null).title).toBe("The old gains stay");
});

test("each number is judged by what the flights say about it", () => {
  const { flown, margins } = comparisonRows(summary({ held_rate: 0.98 }), versus(0.5, [0.1, 0, 0.2], 0.52));
  expect(Object.fromEntries(flown.map((r) => [r.id, r.verdict]))).toEqual({ held_rate: "chance", tilt_rms_deg: "chance", tilt_rms_p95_deg: "chance", gimbal_speed_deg_s: "chance" });
  expect(comparisonRows(summary({ held_rate: 0.98 }), versus(0.01, [0.1, 0, 0.2], 0.9)).flown.map((r) => r.verdict)).toEqual(["better", "worse", "better", "better"]);
  expect(margins.map((r) => r.verdict)).toEqual([null, "better", null, null]);
});

test("a gain at the end of its range is noticed on both ends", () => {
  const gains = { low: { before: 1, after: 0.101, low: 0.1, high: 10 }, middle: { before: 1, after: 1, low: 0.1, high: 10 }, high: { before: 1, after: 9.9, low: 0.1, high: 10 }, linear: { before: 1, after: 0, low: 0, high: 5 } };
  expect(atTheEdge(gains)).toEqual(["low", "high", "linear"]);
});
