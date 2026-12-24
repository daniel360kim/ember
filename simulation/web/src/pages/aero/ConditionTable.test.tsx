// @vitest-environment jsdom
import { useState } from "react";
import { expect, test } from "vitest";
import type { AeroRun, AeroSolution, RunInfo } from "../../api/types";
import { click, press, render } from "../../test/render";
import { ConditionTable } from "./ConditionTable";
import { DEG } from "./curves";
import type { FlowRun } from "./data";

const solved = (n: number, mach: number, alpha: number, phi = 0, rest: Partial<AeroSolution> = {}) =>
  ({ n, mach, alpha: alpha / DEG, phi: phi / DEG, converged: true, warnings: [], ...rest }) as AeroSolution;

const solutions = [solved(0, 0.3, 0), solved(1, 0.3, 8, 0, { converged: false }), solved(2, 0.6, 0, 0, { warnings: ["coarse"] }), solved(3, 0.3, 8, 45)];
const runOf = (found: Partial<AeroRun>): FlowRun => ({ info: {} as RunInfo, found: { failures: [], ...found } as AeroRun });
const run = runOf({ machs: [0.3, 0.6], alphas_deg: [0, 4, 8], phis_deg: [0, 45], solutions });

function Table({ of = run }: { of?: FlowRun }) {
  const [n, choose] = useState(0);
  return <ConditionTable run={of} active={false} selected={of.found!.solutions.find((s) => s.n === n)!} onSelect={choose} />;
}

const current = () => document.querySelector('[aria-pressed="true"][data-n]')?.getAttribute("aria-label");

test("arrow keys choose the next solution and take the focus along", async () => {
  const { get } = await render(<Table />);
  expect(current()).toBe("Mach 0.3, 0°");
  get('[data-n="0"]').focus();
  await press(document.activeElement!, "ArrowRight"); // over the angle that was not solved
  expect(current()).toBe("Mach 0.3, 8°, not converged");
  expect(document.activeElement?.getAttribute("data-n")).toBe("1");
  await press(document.activeElement!, "ArrowLeft");
  await press(document.activeElement!, "ArrowDown");
  expect(current()).toBe("Mach 0.6, 0°, with warnings");
});

test("a sweep of the Mach number alone lies down, and the arrow keys with it", async () => {
  const sweep = runOf({ machs: [0.3, 0.6, 0.9], alphas_deg: [0], phis_deg: [0], solutions: [solved(0, 0.3, 0), solved(1, 0.6, 0)] });
  const { get, container } = await render(<Table of={sweep} />);
  expect([...container.querySelectorAll("tr")].map((row) => row.textContent)).toEqual(["Mach0.30.60.9", "0°"]);
  await press(get('[data-n="0"]'), "ArrowRight");
  expect(current()).toBe("Mach 0.6, 0°");
  await press(get('[data-n="1"]'), "ArrowUp");
  expect(current()).toBe("Mach 0.6, 0°");
});

test("another roll angle keeps the condition if it was solved there", async () => {
  const { get, container } = await render(<Table />);
  await click(get('[data-n="1"]'));
  await click([...container.querySelectorAll("button")].find((b) => b.textContent === "45°")!);
  expect(container.querySelectorAll("[data-n]")).toHaveLength(3); // and straight flight at both speeds, which has no roll angle
  expect(current()).toBe("Mach 0.3, 8°");
  await press(get('[data-n="3"]'), "ArrowLeft");
  expect(current()).toBe("Mach 0.3, 0°");
  expect(container.querySelector('[data-n="3"]')).not.toBeNull(); // still the table for 45°
});

test("what could not be solved is named with the reason", async () => {
  const { container } = await render(<Table of={runOf({ machs: [0.3], alphas_deg: [0, 4], phis_deg: [0], solutions: [solved(0, 0.3, 0)], failures: [{ mach: 0.3, alpha: 4 / DEG, phi: 0, error: "the solution diverged" }] })} />);
  expect(container.textContent).toContain("Mach 0.3, 4° could not be solved. The solution diverged");
});
