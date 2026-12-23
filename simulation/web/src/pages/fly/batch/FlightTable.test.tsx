// @vitest-environment jsdom
import { useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { FlightRow } from "../../../api/types";
import { click, press, render } from "../../../test/render";
import { failuresFirst } from "./batch";
import { FlightTable } from "./FlightTable";

const row = (outcome: FlightRow["outcome"], apogee: number): FlightRow => ({ outcome, apogee, max_tilt: 0.1, landing_speed: 6, drift: 80, parameters: {} });
const flights = failuresFirst([row("landed", 95), row("landed", 91), row("lost_control", 40), row("landed", 93)], [0, 1, 2]);

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  Element.prototype.scrollTo = () => {};
});
afterEach(() => vi.unstubAllGlobals());

function Table({ onOpen }: { onOpen: (n: number) => void }) {
  const [selected, select] = useState<number | null>(null);
  return <FlightTable flights={flights} steered selected={selected} onSelect={select} onOpen={onOpen} />;
}

test("failures stand on top, and a flight with a history opens from the keyboard", async () => {
  const open = vi.fn();
  const { container } = await render(<Table onOpen={open} />);
  const rows = [...container.querySelectorAll("tbody tr")];
  expect(rows.map((r) => r.querySelector("td")!.textContent)).toEqual(["2", "nominal", "1", "3"]);
  await click(rows[0]!);
  expect(open).not.toHaveBeenCalled(); // choosing shows it on the map
  await press(rows[0]!, "Enter");
  expect(open).toHaveBeenLastCalledWith(2);
});

test("only flights that were saved can be replayed", async () => {
  const open = vi.fn();
  const { container } = await render(<Table onOpen={open} />);
  expect(container.querySelectorAll("button[aria-label^='Replay flight']")).toHaveLength(3);
  await click(container.querySelector("button[aria-label='Replay flight 1']")!);
  expect(open.mock.calls).toEqual([[1]]);
  const last = [...container.querySelectorAll("tbody tr")].at(-1)!;
  await click(last);
  await press(last, "Enter");
  expect(open).toHaveBeenCalledTimes(1);
});
