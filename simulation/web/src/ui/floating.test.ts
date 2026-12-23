import { expect, test } from "vitest";
import { place } from "./floating";

const view = { width: 1000, height: 800 };
const size = { width: 200, height: 100 };

test("goes on the wanted side when there is room", () => {
  const anchor = { left: 300, top: 300, width: 80, height: 20 };
  expect(place(anchor, size, view, { side: "bottom" })).toEqual({ left: 300, top: 324 });
  expect(place(anchor, size, view, { side: "top", align: "end" })).toEqual({ left: 180, top: 196 });
  expect(place(anchor, size, view, { side: "right", align: "center" })).toEqual({ left: 384, top: 260 });
});

test("flips and stays on screen", () => {
  expect(place({ left: 900, top: 760, width: 80, height: 20 }, size, view)).toEqual({ left: 792, top: 656 });
  expect(place({ left: 0, top: 10, width: 20, height: 20 }, size, view, { side: "top" })).toEqual({ left: 8, top: 34 });
});
