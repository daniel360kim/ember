// @vitest-environment jsdom
import { act } from "react";
import { beforeAll, expect, test } from "vitest";
import { drawNothing } from "../test/canvas";
import { render } from "../test/render";
import type { ScatterGroup } from "./ScatterChart";

beforeAll(() => drawNothing(500, 200));

test("points are reached with the arrow keys and picked with Enter, also after they have been grouped anew", async () => {
  const { ScatterChart } = await import("./ScatterChart"); // uPlot looks at the screen as it loads
  const picked: string[] = [];
  const chart = (groups: ScatterGroup[]) => <ScatterChart title="Apogee" groups={groups} xLabel="Length" yLabel="Height" onPick={(group, index) => picked.push(`${group} ${index}`)} />;
  const { get, rerender, text } = await render(chart([{ id: "all", label: "all", x: [1, 2, 3], y: [10, 30, 20] }]));
  const plot = get("[role=application]");
  const press = (key: string) => act(async () => void plot.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })));

  await act(async () => plot.focus());
  expect(text()).toContain("Length3Height20"); // the one on top
  await press("ArrowLeft");
  expect(text()).toContain("Length2Height30");
  await press("Enter");
  expect(picked).toEqual(["all 1"]);

  await rerender(chart([{ id: "others", label: "others", x: [1, 3], y: [10, 20] }, { id: "picked", label: "picked", x: [2], y: [30] }]));
  expect(text()).toContain("Length2Height30");
  await press("ArrowDown");
  await press("Enter");
  expect(picked[1]).toBe("others 1");
  await press("Escape");
  await press("Enter");
  expect(picked).toHaveLength(2);
});

test("the mark stays on its point when new points stretch the axes", async () => {
  const { ScatterChart } = await import("./ScatterChart");
  const chart = (x: number[], y: number[]) => <ScatterChart title="Apogee" groups={[{ id: "all", label: "all", x, y }]} xLabel="Length" yLabel="Height" onPick={() => {}} />;
  const { get, rerender } = await render(chart([1, 2, 3], [10, 30, 20]));
  const press = (key: string) => act(async () => void get("[role=application]").dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })));
  const mark = () => get("[style*=translate]").style.transform;

  await act(async () => get("[role=application]").focus());
  await rerender(chart([1, 2, 3, 30], [10, 30, 20, 400]));
  const stretched = mark();
  await press("ArrowLeft");
  await press("ArrowRight");
  expect(stretched).toBe(mark());
});
