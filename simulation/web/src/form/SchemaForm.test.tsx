// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { act, useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { Schemas } from "../api/types";
import { between } from "../domain/parameters";
import { click, render, type } from "../test/render";
import { emptyValue, modelShape } from "./schema";
import { SchemaForm } from "./SchemaForm";

const read = (name: string) => JSON.parse(readFileSync(`${process.cwd()}/mock/fixtures/${name}.json`, "utf8")) as unknown;
const schemas = read("schemas") as Schemas;

beforeEach(() => {
  vi.stubGlobal("fetch", async (url: string) => Response.json(read(url.split("/").pop()!)));
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  Element.prototype.scrollIntoView = () => {};
});
afterEach(() => vi.unstubAllGlobals());

type Props = Partial<Parameters<typeof SchemaForm>[0]>;

async function mount(document: keyof Schemas, model: string, initial: object, props: Props = {}) {
  let current: Record<string, unknown> = { ...(emptyValue(modelShape(schemas[document], model)) as object), ...initial };
  const paths: string[] = [];
  function Host() {
    const [value, setValue] = useState(current);
    return (
      <SchemaForm
        schema={schemas[document]}
        model={model}
        value={value}
        onChange={(next, path) => {
          current = next as Record<string, unknown>;
          paths.push(path);
          setValue(current);
        }}
        {...props}
      />
    );
  }
  const view = await render(<Host />);
  const label = (text: string) => [...view.container.querySelectorAll("label")].find((l) => l.textContent === text);
  const field = (text: string) => {
    const control = document_(label(text)?.htmlFor);
    if (!control) throw new Error(`no field ${text}`);
    return control as HTMLInputElement;
  };
  const button = (text: string, inside: ParentNode = globalThis.document) => {
    const found = [...inside.querySelectorAll<HTMLElement>("button, [role=option], [role=menuitem]")].find((b) => b.textContent?.trim() === text || b.getAttribute("aria-label") === text);
    if (!found) throw new Error(`no button ${text}`);
    return found;
  };
  const choose = async (text: string, option: string) => {
    await click(field(text));
    await click(button(option, globalThis.document.querySelector("[role=listbox]")!)); // other fields may have a value of this name
  };
  return { ...view, value: () => current, paths, label, field, button, choose };
}

const document_ = (id: string | undefined) => (id ? globalThis.document.getElementById(id) : null);

test("edits SI values through display units and reports the path", async () => {
  const form = await mount("vehicle", "FinSet", { span: 0.05 });
  expect(form.field("Span").value).toBe("50");
  await type(form.field("Span"), "62.5");
  expect(form.value().span).toBe(0.0625);
  expect(form.paths).toEqual(["span"]);
});

test("a changed field offers its default back", async () => {
  const form = await mount("vehicle", "FinSet", { count: 5 });
  await click(form.button("Reset Count to its default"));
  expect(form.value().count).toBe(3);
  expect(() => form.button("Reset Count to its default")).toThrow();
});

test("blank means null where the schema allows it", async () => {
  const form = await mount("vehicle", "NoseCone", { length: 0.2, diameter: 0.05 });
  await type(form.field("Wall thickness"), "");
  expect(form.value().wall_thickness).toBeNull();
  await type(form.field("Length"), "");
  expect(form.value().length).toBe(0.2);
});

test("advanced fields stay folded until asked for, or until one is wrong", async () => {
  const form = await mount("vehicle", "FinSet", {});
  expect(form.label("Rotation")).toBeUndefined();
  await click(form.button("Advanced"));
  expect(form.label("Rotation")).toBeDefined();
  const failing = await mount("vehicle", "FinSet", {}, { errors: [{ path: "stages.0.parts.2.rotation_deg", message: "too much" }], at: "stages.0.parts.2" });
  expect(failing.field("Rotation").getAttribute("aria-invalid")).toBe("true");
  expect(failing.text()).toContain("too much");
});

test("fields can be put first and named better", async () => {
  const { container, label } = await mount("vehicle", "BodyTube", { length: 0.5, diameter: 0.05 }, { omit: ["name"], lead: ["wall_thickness", "mass_override"], labels: { "BodyTube.mass_override": "Weighed mass" } });
  const labels = [...container.querySelectorAll("label")].map((l) => l.textContent);
  expect(labels.slice(0, 4)).toEqual(["Wall thickness", "Weighed mass", "Length", "Diameter"]);
  expect(labels.filter((l) => l === "Wall thickness")).toHaveLength(1);
  expect(label("CG override")).toBeUndefined(); // the other advanced fields stay folded
});

test("an absent object is switched on with its defaults and off again", async () => {
  const form = await mount("vehicle", "MotorMount", { motor: "Estes F15" });
  await click(form.button("Gimbal"));
  expect(form.value().gimbal).toMatchObject({ pivot: null, limit_deg: 5, model: "second_order" });
  await type(form.field("Pivot"), "90");
  expect(form.value().gimbal).toMatchObject({ pivot: 0.09 });
  expect(form.paths.at(-1)).toBe("gimbal.pivot");
  await click(form.button("Gimbal"));
  expect(form.value().gimbal).toBeNull();
});

test("changing the type keeps what both types have", async () => {
  const form = await mount("mission", "MissionSpec", { vehicle: "atlas", controller: { type: "pid", kp: 1.5, ki: 0.2, kd: 0.3, integral_limit_deg: 2, schedule: "none" } });
  await form.choose("Controller", "Firmware");
  expect(form.value().controller).toEqual({ type: "firmware", source: null, kp: 1.5, ki: 0.2, kd: 0.3, policy: null, opens_parachute: true });
  await form.choose("Controller", "None");
  expect(form.value().controller).toEqual({ type: "none" });
});

test("a material is picked by name or defined on the spot", async () => {
  const form = await mount("vehicle", "BodyTube", { length: 1, diameter: 0.1 });
  await form.choose("Material", "PLA1240 kg/m³");
  expect(form.value().material).toBe("pla");
  await form.choose("Material", "Custom");
  expect(form.value().material).toMatchObject({ density: null, youngs_modulus: 3e9 });
  await type(form.field("Density"), "1300");
  expect(form.value().material).toMatchObject({ density: 1300 });
});

test("number lists take ranges", async () => {
  const form = await mount("aero", "AeroRunSpec", { vehicle: "atlas" }, { omit: ["vehicle"] });
  expect(form.label("Vehicle")).toBeUndefined();
  await type(form.field("Alphas"), "0:2:6, 10");
  expect(form.value().alphas_deg).toEqual([0, 2, 4, 6, 10]);
  await type(form.field("Alphas"), "0:x");
  expect(form.text()).toContain("not a number or start:step:stop");
  expect(form.value().alphas_deg).toEqual([0, 2, 4, 6, 10]);
});

test("lists of objects grow, move and shrink; an open entry stays open when it moves", async () => {
  const stage = { body: [{ ...(emptyValue(modelShape(schemas.vehicle, "NoseCone")) as object), name: "Nose" }, { ...(emptyValue(modelShape(schemas.vehicle, "BodyTube")) as object), name: "Tube" }] };
  const form = await mount("vehicle", "Stage", stage);
  const names = () => (form.value().body as { name: string }[]).map((c) => c.name);
  await click([...form.container.querySelectorAll("button")].find((b) => b.textContent?.startsWith("Tube"))!);
  expect(form.label("Diameter")).toBeDefined();
  const menus = form.container.querySelectorAll('[aria-label="Move, duplicate or remove"]');
  await click(menus[1]!);
  await click(form.button("Move up"));
  expect(names()).toEqual(["Tube", "Nose"]);
  expect(form.container.querySelector('[aria-expanded="true"] ~ *, [aria-expanded="true"]')).not.toBeNull();
  expect(form.field("Diameter")).toBeDefined(); // still the tube, now first
  await click(form.container.querySelectorAll('[aria-label="Move, duplicate or remove"]')[1]!);
  await click(form.button("Remove"));
  expect(names()).toEqual(["Tube"]);
  await click([...form.container.querySelectorAll("button")].find((b) => b.textContent === "Add")!);
  await click(form.button("Transition"));
  expect((form.value().body as { type: string }[]).at(-1)!.type).toBe("transition");
});

test("plain rows are edited in a table", async () => {
  const form = await mount("mission", "GuidanceSpec", { type: "attitude_profile", profile: [{ time: 0, tilt_deg: 0, azimuth_deg: 0 }] });
  const cells = form.container.querySelectorAll<HTMLInputElement>("td input");
  expect(cells).toHaveLength(3);
  await type(cells[1]!, "4");
  expect(form.value().profile).toEqual([{ time: 0, tilt_deg: 4, azimuth_deg: 0 }]);
  expect(form.paths.at(-1)).toBe("profile.0.tilt_deg");
});

test("dictionaries get named entries", async () => {
  const form = await mount("calibrate", "CalibrationSpec", { vehicle: "atlas", log: "x.csv" }, { choices: { "columns.keys": [{ value: "altitude", label: "Altitude" }] } });
  await click([...form.container.querySelectorAll("button")].find((b) => b.textContent?.startsWith("Columns"))!);
  await click([...form.container.querySelectorAll("button")].find((b) => b.textContent === "Add an entry")!);
  await click(form.button("Altitude"));
  expect(form.value().columns).toEqual({ altitude: "" });
  await type(form.field("altitude"), "alt_m");
  expect(form.value().columns).toEqual({ altitude: "alt_m" });
  await click(form.button("Remove altitude"));
  expect(form.value().columns).toEqual({});
});

test("dispersions are switched on with their usual spread", async () => {
  const form = await mount("mission", "DispersionSpec", {});
  await act(async () => {}); // the parameter list has arrived
  await click([...form.container.querySelectorAll("button")].find((b) => b.textContent?.startsWith("Motor"))!);
  await click(form.container.querySelector('input[aria-label="Total impulse"]')!);
  expect(form.value().parameters).toEqual({ thrust_scale: between(0.95, 1.05) });
});
