// @vitest-environment jsdom
import { expect, test } from "vitest";
import type { Evaluation } from "../../../domain/training";
import { press, render } from "../../../test/render";
import { Strip } from "./Strip";

const evaluation = (iteration: number, success_rate: number) => ({ iteration, success_rate }) as Evaluation;
const EVALUATIONS = [evaluation(0, 0.05), evaluation(10, 0.9), evaluation(20, 0.992), evaluation(30, 0.98)];

test("the keyboard goes through the training, and no further than it has got", async () => {
  const seen: number[] = [];
  const strip = (shown: number) => <Strip evaluations={EVALUATIONS} shown={shown} best={20} expected={9} reference={0.984} verb="held" onShow={(i) => seen.push(i)} touring={false} onTour={() => {}} />;
  const { get, rerender, text } = await render(strip(20));
  const slider = get('[role="slider"]');
  expect(slider.getAttribute("aria-valuetext")).toBe("Iteration 20, 99.2 % held");
  expect(text()).toContain("best");
  await press(slider, "ArrowRight");
  await press(slider, "Home");
  await rerender(strip(30));
  await press(slider, "ArrowRight");
  await press(slider, "End");
  await press(slider, "ArrowLeft");
  expect(seen).toEqual([30, 0, 20]);
});
