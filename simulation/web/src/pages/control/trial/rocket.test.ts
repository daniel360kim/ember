import { expect, test } from "vitest";
import type { ParameterInfo, RunInfo } from "../../../api/types";
import { calibrationsOf } from "./rocket";

const parameters = [{ name: "thrust_scale", group: "motor" }, { name: "wind_offset", group: "air" }, { name: "launch_tilt", group: "launch" }] as ParameterInfo[];
const fixed = (low: number) => ({ distribution: "fixed" as const, low, high: null });
const run = (id: string, vehicle: string | undefined, dispersions: object | undefined, kind = "calibrate") => ({ id, name: id, kind, vehicle, summary: { dispersions } }) as unknown as RunInfo;

test("calibrations of this rocket, without what is about one day", () => {
  const runs = [
    run("a", "Atlas", { thrust_scale: fixed(0.95), wind_offset: fixed(2) }), run("only the wind", "Atlas", { wind_offset: fixed(2) }), run("other rocket", "Sparrow", { thrust_scale: fixed(1.1) }),
    run("no result", "Atlas", undefined), run("flight", "Atlas", { thrust_scale: fixed(1.1) }, "flight"), run("old", undefined, { thrust_scale: fixed(1.1) }),
  ];
  expect(calibrationsOf("Atlas", runs, parameters)).toEqual([{ id: "a", name: "a", corrections: { thrust_scale: fixed(0.95) } }]);
});
