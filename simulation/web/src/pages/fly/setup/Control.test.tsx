// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { FieldError, Schemas } from "../../../api/types";
import { click, render } from "../../../test/render";
import { Control } from "./Control";
import { defaultMission, problemsOf, type Mission } from "./mission";

const read = (name: string) => JSON.parse(readFileSync(`${process.cwd()}/mock/fixtures/${name}.json`, "utf8")) as unknown;
const schema = (read("schemas") as Schemas).mission;
const vehicle = { name: "Atlas", stages: [{ name: "sustainer", body: [], parts: [], motors: [{ name: "main", gimbal: { limit_deg: 5 } }] }] } as unknown as VehicleSpec;
const usual = defaultMission(schema, vehicle, 0.95);

const SAVED = [{
  id: "soft", name: "Soft landing", description: "", modified: "2026-01-14T10:15:00Z", vehicle: null,
  controller: { ...usual.controller, kp: 0.4 }, estimator: { type: "ekf", rate: null },
}];

beforeEach(() => {
  vi.stubGlobal("fetch", async (url: string) => Response.json(url.endsWith("/controllers") ? SAVED : read(url.split("/").pop()!)));
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  Element.prototype.scrollIntoView = () => {};
});
afterEach(() => vi.unstubAllGlobals());

let mission: Mission;
function Host({ refused = [] }: { refused?: FieldError[] }) {
  const [value, setValue] = useState(usual);
  mission = value;
  return <Control schema={schema} mission={value} usual={usual} errors={[...problemsOf(value, vehicle, {}), ...refused]} steering={null} onChange={setValue} />;
}

const button = (text: string) => [...document.querySelectorAll<HTMLElement>("button, [role=option]")].find((b) => b.textContent?.startsWith(text))!;
const field = (label: string) => document.getElementById([...document.querySelectorAll("label")].find((l) => l.textContent === label)!.htmlFor)!;
const count = (text: string, inside: string) => inside.split(text).length - 1;

test("another controller of the same family keeps the gains", async () => {
  await render(<Host />);
  const gains = "kp" in usual.controller ? usual.controller.kp : null;
  await click(field("Controller"));
  await click(button("Firmware"));
  expect(mission.controller).toMatchObject({ type: "firmware", kp: gains, opens_parachute: true });
  await click(button("Details"));
  await click(document.querySelector("[role=switch][aria-label='Opens parachute']")!);
  expect(mission.controller).toMatchObject({ opens_parachute: false });
});

test("a mistake is shown once, where it can be corrected", async () => {
  const { text } = await render(<Host />);
  await click(field("Hold"));
  await click(button("A schedule"));
  expect(count("Add at least one attitude", text())).toBe(1);
  await click(button("Add"));
  await click(button("Add"));
  expect(mission.guidance.profile.map((knot) => knot.time)).toEqual([0, 1]); // each a second after the one before
  expect(problemsOf(mission, vehicle, {})).toEqual([]);
});

test("a refusal of the server lands at its field", async () => {
  const { container } = await render(<Host refused={[{ path: "controller.kp", message: "Input should be greater than 0" }, { path: "launch.rail_length", message: "elsewhere" }]} />);
  expect([...container.querySelectorAll("[role=alert]")].map((e) => e.textContent)).toEqual(["Input should be greater than 0"]);
  expect(field("Kp, on tilt").getAttribute("aria-invalid")).toBe("true");
});

test("a saved controller goes by its name, brings its filter, and leaves with its gains", async () => {
  await render(<Host />);
  await click(field("Controller"));
  await click(button("Soft landing"));
  expect(mission.controller).toMatchObject({ type: "pid", kp: 0.4 });
  expect(mission.estimator.type).toBe("ekf");
  expect(field("Controller").textContent).toContain("Soft landing");
  await click(field("Controller"));
  await click(button("PIDas on"));
  expect(mission.controller).toEqual(usual.controller);
  expect(field("Controller").textContent).toContain("PID");
});
