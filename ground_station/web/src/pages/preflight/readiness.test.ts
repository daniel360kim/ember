import { expect, test } from "vitest";
import type { Check, CheckStatus } from "@/api/types";
import { listed } from "@/domain/overrides";
import { readinessOf, sorted } from "./readiness";

const check = (id: string, status: CheckStatus, group = "Power", on = false): Check => ({
  id, group, title: id, status, value: null, detail: "", action: null, override: status === "ok" ? null : { on, refused: null },
});
const list = (done: boolean, overridden = false) => [{ id: "a", text: "Area clear", done, overridden }];
const idle = { phase: "IDLE" } as const;

test("only a refusal says that it cannot be armed; a failed check is advice", () => {
  const auto = [check("Battery", "fail"), check("Card", "warn")];
  expect(readinessOf(idle, "The parachute servo is not stowed.", { auto, manual: [] })).toEqual({ title: "Cannot be armed", tone: "danger", text: "The parachute servo is not stowed." });
  const advice = readinessOf(idle, null, { auto, manual: [] });
  expect(advice.title).toBe("Not ready");
  expect(advice.text).toContain("Battery");
  expect(advice.text).not.toContain("Card");
});

test("it is ready only when nothing is wrong, open or still being checked", () => {
  const of = (status: CheckStatus, done = true) => readinessOf(idle, null, { auto: [check("Gyro", status)], manual: list(done) }).title;
  expect([of("warn"), of("unknown"), of("busy"), of("ok", false), of("ok")]).toEqual(["Look first", "Look first", "Wait", "Your list", "Ready"]);
});

test("what is overridden no longer counts, but it is never simply ready", () => {
  const auto = [check("Battery", "fail", "Power", true), check("Gyro", "ok")];
  expect(readinessOf(idle, null, { auto, manual: list(false) }).title).toBe("Your list");
  const { title, tone, text } = readinessOf(idle, null, { auto, manual: list(false, true) });
  expect([title, tone]).toEqual(["Ready, with overrides", "warn"]);
  expect(text).toContain("Battery and Area clear");
  expect(readinessOf(idle, null, { auto: [...auto, check("Card", "fail")], manual: [] })).toMatchObject({ title: "Not ready", text: expect.not.stringContaining("Battery") as string });
  const { attention, overridden } = sorted(auto, { Battery: "fail" });
  expect([attention, overridden.map((c) => c.id)]).toEqual([[], ["Battery"]]);
});

test("a test that is running is a reason to wait, not a fault", () => {
  expect(readinessOf(idle, "Wait until the test is over.", { auto: [check("tests", "busy")], manual: [] })).toMatchObject({ title: "Wait", tone: "accent" });
});

test("once armed, it says so whatever the checks say", () => {
  expect(readinessOf({ phase: "ARMED" }, "The board is armed already.", { auto: [check("Battery", "fail")], manual: [] }).title).toBe("Armed");
});

test("the worst comes first, the rest stays in its groups, and what has just healed keeps its place", () => {
  const auto = [check("a", "ok"), check("b", "warn"), check("c", "fail", "Storage"), check("d", "busy", "Sensors"), check("e", "ok")];
  const { attention, groups } = sorted(auto, { e: "fail" });
  expect(attention.map((c) => c.id)).toEqual(["c", "e", "b"]);
  expect(groups.map((g) => [g.name, g.checks.map((c) => c.id)])).toEqual([["Power", ["a"]], ["Sensors", ["d"]]]);
});

test("names in a sentence", () => {
  expect([listed(["a"]), listed(["a", "b"]), listed(["a", "b", "c", "d", "e", "f"])]).toEqual(["a", "a and b", "a, b, c, d and 2 more"]);
});
