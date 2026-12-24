// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test } from "vitest";
import type { RunInfo } from "../../api/types";
import { parseRoute } from "../../app/router";
import { MOST_OTHERS, useOverlay } from "../../domain/overlay";
import { useRunsStore } from "../../state/runs";
import { click, render } from "../../test/render";
import { useCompared } from "./data";
import { FlightList } from "./FlightList";

const run = (id: string, rest: Partial<RunInfo> = {}) => ({ id, name: id, kind: "flight", status: "done", created: "2026-07-01T10:00:00Z", progress: 1, summary: { outcome: "landed", apogee: 95.04 }, ...rest }) as RunInfo;
/** Its nominal flight gets higher than most of the others. */
const BATCH = { flights: 200, landed_rate: 0.94, spread: { apogee: { p50: 91.9, p5: 80, p95: 99, mean: 91, std: 5 } }, nominal: { outcome: "landed", apogee: 95.8 } };
const picked = () => parseRoute(location.hash).query.with ?? "";
const box = (name: string) => document.querySelector<HTMLInputElement>(`input[aria-label="Compare with ${name}"]`)!;

beforeEach(async () => {
  location.hash = "#/fly/main";
  await act(async () =>
    useRunsStore.setState({
      runs: [run("main"), run("a"), run("b"), run("c"), run("d"), run("e"), run("f"), run("broken", { status: "failed", summary: {} }), run("batch", { summary: BATCH }), run("only up", { summary: { ...BATCH, landed_rate: undefined } }), run("old batch", { summary: { ...BATCH, landed_rate: undefined, success_rate: 1, outcome: "landed", apogee: 95.8 } }), run("training", { kind: "train" })],
    }),
  );
});

test("ticked flights are laid over the open one and keep their places", async () => {
  await render(<FlightList open={{ run: "main", n: 0 }} run="main" />);
  expect(box("main").checked).toBe(true);
  expect(box("main").disabled).toBe(true);
  await click(box("a"));
  await click(box("b"));
  await click(box("c"));
  expect(picked()).toBe("a,b,c");
  await click(box("b"));
  expect(picked()).toBe("a,,c"); // c keeps its colour
  await click(box("d"));
  expect(picked()).toBe("a,d,c");
});

test("no more than can be told apart", async () => {
  await render(<FlightList open={{ run: "main", n: 0 }} run="main" />);
  for (const name of ["a", "b", "c", "d", "e", "f"]) await click(box(name));
  expect(picked().split(",")).toHaveLength(MOST_OTHERS);
  expect(box("f").checked).toBe(false);
});

test("lists flights only, says how they went, and offers nothing to compare without one on screen", async () => {
  const { container, text } = await render(<FlightList open={null} run={null} />);
  expect(container.querySelectorAll("li")).toHaveLength(11);
  expect(container.querySelector("input[type=checkbox]")).toBeNull();
  expect(text()).toContain("95 m");
  expect(text()).toContain("94 % land safely, median 91.9 m");
  expect(text().match(/median 91.9 m/g)).toHaveLength(3);
  expect(text().match(/land safely/g)).toHaveLength(1); // nobody knows that of flights that end at the top, or of old batches, which counted those as well
  expect(text()).not.toContain("95.8");
  expect(text()).toContain("Could not be computed");
});

test("what cannot be loaded is not drawn", async () => {
  const Names = () => <p>{useCompared(useOverlay().slots).length}</p>;
  location.hash = "#/fly/main?with=gone";
  const { text } = await render(<Names />);
  expect(text()).toBe("0");
});
