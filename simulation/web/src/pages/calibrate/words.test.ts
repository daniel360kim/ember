import { expect, test } from "vitest";
import { estimatesOf, type CalibratedChannel, type Calibration, type Estimate, type ParameterEstimate } from "./calibration";
import { clauseOf, decimalsOf, differenceText, headline, intervalText, isSurprising, listed, putIn, readingText, saying, verdictOf } from "./words";

/** An estimate `off` usual spreads away from the usual value. */
function estimate(name: string, unit: string, spread: number, off: number, deviation: number, more: Partial<ParameterEstimate> = {}): ParameterEstimate {
  const factor = unit === "x";
  const at = (z: number) => (factor ? Math.exp(spread * z) : spread * z);
  const width = deviation / spread;
  return {
    name, unit, spread, usual: factor ? 1 : 0, value: at(off), deviation: factor ? at(off) * deviation : deviation, interval: [at(off - 1.96 * width), at(off + 1.96 * width)], learned: 1 - Math.min(1, width) ** 2,
    parameter: name.split(".")[0]!, component: 0, of_the_day: false, ...more,
  };
}

const plain = (text: string) => text.replaceAll("\u00a0", " ");

test("numbers have the digits their uncertainty deserves", () => {
  expect([0.76, 0.13, 5.4, 12, 0.0998, 0].map(decimalsOf)).toEqual([1, 2, 0, 0, 2, 2]);
  expect(plain(readingText({ unit: "x", usual: 1, value: 0.9529, deviation: 0.0076 }))).toBe("-4.7 ± 0.8 %");
  expect(readingText({ unit: "rad", usual: 0, value: 0.0092, deviation: 0.00235 })).toBe("+0.53 ± 0.13°");
  expect(plain(readingText({ unit: "m/s", usual: 0, value: 0.842, deviation: 0.531 }))).toBe("+0.8 ± 0.5 m/s");
  expect(plain(differenceText({ unit: "x", usual: 1 }, 1.12))).toBe("+12 %");
  expect(plain(differenceText({ unit: "m", usual: 0 }, -0.002))).toBe("-2 mm");
});

test("a verdict is about what is sure", () => {
  const thrust = (off: number, deviation: number) => estimate("thrust_scale", "x", 0.051, off, deviation);
  expect(verdictOf(thrust(-1, 0.01))).toBe("different");
  expect(verdictOf(thrust(-0.2, 0.01))).toBe("same");
  expect(verdictOf(thrust(-0.2, 0.045))).toBe("unknown");
  expect(plain(saying(thrust(-1, 0.01)))).toBe("The motor gave 5.0 % less total impulse than its curve.");
  expect(plain(saying(thrust(0.1, 0.01)))).toBe("The motor gave the total impulse of its curve, give or take 3 %.");
  expect(saying(thrust(0.1, 0.045))).toBe("This log hardly tells. It may be off by as much as usual.");
  // Half as much again as the uncertainty is no proof, but it would be wrong to say that all is as it should be.
  expect(plain(saying(thrust(-0.9, 0.03)))).toBe("Perhaps the motor gave 4 % less total impulse than its curve. This log does not settle it.");
  // Between 4 percent more and 6 less: "give or take" has to reach the far end.
  expect(plain(saying(thrust(-0.2, 0.026)))).toBe("The motor gave the total impulse of its curve, give or take 6 %.");
  expect(isSurprising(thrust(-3.2, 0.01))).toBe(true);
  expect(plain(intervalText(thrust(-1, 0.01)))).toBe("With 95 percent probability between -6.8 and -3.1 %. Usually within 5.2 %.");
});

test("impulse, burn time and average thrust of a motor go together", () => {
  // The force is that of the curve times the first and divided by the second: ember_sim/propulsion/bank.py.
  const impulse = estimate("thrust_scale", "x", 0.05, Math.log(0.958) / 0.05, 0.004);
  const time = estimate("burn_time_scale", "x", 0.05, Math.log(1.026) / 0.05, 0.003);
  const drag = estimate("ca_scale", "x", 0.105, 1.5, 0.02);
  const found = estimatesOf({ parameters: [impulse, time, drag], correlations: [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]] });
  expect(found.map((e) => e.name)).toEqual(["thrust_scale", "burn_time_scale", "average_thrust", "ca_scale"]);
  expect(found.slice(0, 3).map((e) => plain(saying(e)))).toEqual([
    "The motor gave 4.2 % less total impulse than its curve.", "The motor burned 2.6 % longer than its curve.", "The motor pushed 6.6 % less than its curve on average.",
  ]);
  const thrust = found[2]!;
  expect(thrust.deviation / thrust.value).toBeCloseTo(Math.sqrt(0.004 ** 2 + 0.003 ** 2 - 0.004 * 0.003), 9);
  expect(putIn({ vehicle: "Sparrow", parameters: { thrust_scale: 0.95, burn_time_scale: 1.03 } }, "average_thrust")).toBeCloseTo(0.95 / 1.03, 9);
  expect(putIn({ vehicle: "Sparrow", parameters: { ca_scale: 1.1 } }, "average_thrust")).toBeNull();
  // One alone says nothing else.
  expect(estimatesOf({ parameters: [impulse, drag], correlations: [[1, 0], [0, 1]] })).toEqual([impulse, drag]);
});

test("the sign of an estimate decides about the words", () => {
  expect(plain(clauseOf(estimate("ca_scale", "x", 0.105, 1.5, 0.02)))).toBe("the drag is 17 % higher than in the vehicle file");
  // Positive about world x leans to the south, positive about y to the east: ember_sim/dynamics/plant.py, LaunchGuide.
  expect(clauseOf(estimate("launch_tilt.x", "rad", 0.0175, 1, 0.001))).toContain("further to the south");
  expect(clauseOf(estimate("launch_tilt.y", "rad", 0.0175, 1, 0.001))).toContain("further to the east");
  expect(clauseOf(estimate("wind_offset.north", "m/s", 3, -1, 0.2))).toContain("to the south");
  expect(listed(["a", "b", "c"])).toBe("a, b and c");
});

test("the headline names what is most unusual about the rocket, not the wind", () => {
  const channels = [{ name: "altitude" }, { name: "specific_force.z" }] as CalibratedChannel[];
  const result = (parameters: ParameterEstimate[], more: Partial<Calibration> = {}) => headline({ parameters, errors: {}, converged: true, apogee: null, channels, ...more });
  const thrust = estimate("thrust_scale", "x", 0.051, -1, 0.01);
  const drag = estimate("ca_scale", "x", 0.105, 2, 0.01);
  const wind = estimate("wind_offset.east", "m/s", 3, 2.5, 0.3, { of_the_day: true });
  const found = result([thrust, wind, drag]);
  expect([found.tone, found.title.startsWith("The drag"), found.others.map((e: Estimate) => e.name)]).toEqual(["accent", true, ["thrust_scale", "wind_offset.east"]]);
  const usual = estimate("thrust_scale", "x", 0.051, 0.1, 0.01);
  expect(result([usual])).toEqual({ tone: "ok", title: "The vehicle file fits this flight", others: [] });
  // More thrust or less drag: something is off, but nobody can say what.
  const apogee = { recorded: 5231, before: 4840, after: 5234, low: 5230, expected: 5231, high: 5232 };
  expect(result([usual], { chance: 1e-4, apogee })).toMatchObject({ tone: "accent", title: "The rocket flew 8.1 % higher than its file says, and the log does not tell why" });
  expect(result([usual], { chance: 1e-4 }).title).toBe("The rocket did not climb as its file says, and the log does not tell why");
  expect(result([usual], { chance: null }).tone).toBe("ok");
  const errors = { force: { strength: 0.4, time: 1 } };
  expect(result([thrust], { errors }).title).toBe("These parameters do not explain the flight");
  expect(result([thrust], { errors, channels: channels.slice(0, 1) }).title).toBe("These parameters do not explain the climb that the altimeter shows");
  expect(result([thrust], { converged: false }).tone).toBe("warn");
});

test("what was put into a simulated flight, by component", () => {
  const flight = { vehicle: "Atlas", parameters: { thrust_scale: 0.95, gimbal_bias: [0.01, -0.02], wind_offset: [1, -0.8, 0] } };
  expect(["thrust_scale", "gimbal_bias.y", "wind_offset.north", "ca_scale"].map((name) => putIn(flight, name))).toEqual([0.95, -0.02, -0.8, null]);
});
