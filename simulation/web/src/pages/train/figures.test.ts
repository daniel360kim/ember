import { expect, test } from "vitest";
import type { RunInfo } from "../../api/types";
import type { Training } from "../../domain/training";
import { headlineOf } from "./figures";

const best = { iteration: 40, cost: 1, success_rate: 0.97, tilt_mean: 3, tilt_p95: 8, tilt_final: 2 };
const info = { summary: { best, iterations: 40 } } as unknown as RunInfo;
const figure = (task: object, id: string) => headlineOf(info, { task: task as Training["task"], period: 0.01, iterations: 40, speed: null }).find((f) => f.id === id)!;

test("what counts as a success stands next to its share, with the limits of the task", () => {
  const climb = { type: "ascent", max_tilt_deg: 30, guidance: { type: "vertical" } };
  expect(figure(climb, "success")).toMatchObject({ label: "Held to burnout", hint: "Flights of the evaluation that keep the nose within 30° of the vertical until burnout, with the best policy" });
  expect(figure(climb, "tilt").hint).toBe("19 of 20 flights stay below it. A flight ends as lost at 30°.");
  const leaning = { ...climb, guidance: { type: "launch_attitude" } };
  expect(figure(leaning, "success").hint).toContain("within 30° of where it should point");
  expect(figure(leaning, "tilt").hint).toBe("19 of 20 flights stay below it."); // which is not what ends one
  const land = { type: "landing", max_tilt_deg: 60, touchdown_speed: 2, touchdown_tilt_deg: 10 };
  expect(figure(land, "success")).toMatchObject({ label: "Landed", hint: "Flights of the evaluation that touch down slower than 2 m/s and within 10° of upright, with the best policy" });
});
