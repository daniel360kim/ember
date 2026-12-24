import { expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import { alike, axesOf, bestLine, limitText, outcomeOf, priceOf, remarksOf, ROUND, stateOf, sticksOut, summaryText, vehicleOf, type Design, type Study } from "./study";

const plain = (text: string) => text.replaceAll("\u00a0", " ");
const design = (iteration: number, span: number, apogee: number, stability: number, more: Partial<Design> = {}): Design => ({ iteration, values: [span], metrics: { apogee, min_stability: stability, mass: 0.2 }, usable: stability >= 1.5, problem: "", ...more });
const study = (changes: Partial<Study> = {}): Study => ({
  objective: { name: "maximize_apogee", metric: "apogee", target: null },
  variables: [{ path: "stages.0.parts.0.span", label: "fins span", unit: "m", display_unit: "mm", display_scale: 1000, low: 0.03, high: 0.09 }],
  limits: [{ metric: "rail_exit_speed", low: 14, price: 0 }, { metric: "min_stability", low: 1.5, price: 45 }],
  designs: [design(0, 0.06, 607, 1.6), design(1, 0.05, 640, 1.55), design(1, 0.03, 700, 0.9), design(2, 0.045, 661, 1.501), design(2, 0.08, 560, 2.2), design(2, 0.02, 0, 0, { metrics: {}, problem: "fins break", usable: false })],
  best: 3, slopes: {}, finished: "settled", notes: [], ...changes,
});

test("what a study has come to, and what stops it", () => {
  const { tone, title, text } = outcomeOf(study(), false);
  expect([tone, title]).toEqual(["ok", "54 m higher, 661 m instead of 607 m"]);
  expect(text).toBe("What stops it is the limit on least stability: 0.1 cal less would take it 4.5 m higher. 6 designs were tried, until nothing better was to be found.");
  expect(outcomeOf(study(), true).title).toBe("Apogee 661 m so far");
  expect(outcomeOf(study({ best: 0 }), false)).toMatchObject({ tone: "neutral", title: "The rocket as it is was the best" });
  expect(outcomeOf(study({ limits: [], finished: "iterations" }), false).text).toBe("6 designs were tried. More rounds may find a better one.");
});

test("a result that is none is not sold as one", () => {
  const missed = outcomeOf(study({ best: 2 }), false);
  expect([missed.tone, missed.title]).toEqual(["warn", "No design keeps all limits"]);
  expect(missed.text).toBe("The closest of 6 designs has a least stability of 0.9 cal instead of at least 1.5 cal.");
  const crashed = study({ designs: [design(0, 0, 0, 0, { metrics: {}, problem: "no motor", usable: false })], best: 0 });
  expect(outcomeOf(crashed, false)).toMatchObject({ tone: "warn", title: "No design could be flown", text: "no motor" });
  // Better than a rocket that was not allowed to fly like that in the first place.
  const [first, ...others] = study().designs;
  const loose = outcomeOf(study({ designs: [{ ...first!, usable: false }, ...others] }), false);
  expect(loose.text).toContain("The rocket as it is does not keep the limits.");
});

test("dimensions that make no difference are told", () => {
  const same = study().designs.map((d) => ({ ...d, metrics: { ...d.metrics, ...(d.problem ? {} : { apogee: 607 }) } }));
  expect(outcomeOf(study({ designs: same }), false)).toEqual({ tone: "warn", title: "None of this changes the apogee", text: "All designs have 607 m. Vary other dimensions, or look for something else." });
});

test("goals other than height have words of their own", () => {
  const target = (wanted: number) => outcomeOf(study({ objective: { name: "target_apogee", metric: "apogee", target: wanted } }), false).title;
  expect([target(661.2), target(700), target(650)]).toEqual(["On target, 661 m", "661 m, 39 m short of the target", "661 m, 11 m above the target"]);
  const light = study({ objective: { name: "minimize_mass", metric: "mass", target: null } });
  light.designs[3]!.metrics.mass = 0.188;
  light.limits[1]!.price = 0.02;
  expect(outcomeOf(light, false).title).toBe("12 g lighter, 188 g instead of 200 g");
  expect(outcomeOf(light, false).text).toContain("0.1 cal less would make it 2 g lighter");
});

test("limits and their prices", () => {
  const [speed, stability] = study().limits as [Study["limits"][0], Study["limits"][0]];
  expect([limitText(stability), limitText({ metric: "max_acceleration", high: 98.0665, price: null })]).toEqual(["at least 1.5 cal", "at most 10 g"]);
  expect([priceOf(speed, "apogee"), priceOf({ ...stability, price: null }, "apogee")]).toEqual([null, null]);
  expect(study().designs.slice(0, 4).map((d) => stateOf(stability, d))).toEqual(["kept", "kept", "broken", "touched"]);
  expect(stateOf(speed, study().designs[0]!)).toBe("unknown");
});

test("axes start with what matters most, and leave out what does not differ", () => {
  expect(axesOf(study()).map((a) => a.id)).toEqual(["min_stability.low", "rail_exit_speed.low", "variable.0", ROUND]);
  const [span] = study().variables;
  const two = study({ limits: [], variables: [span!, { ...span!, label: "tube length", low: 0.3, high: 0.6 }], slopes: { apogee: [-800, -400] } });
  expect(axesOf(two).map((a) => a.label)).toEqual(["Tube length", "Fins span", "Least stability", "Round"]);
});

test("remarks about the best design", () => {
  expect(remarksOf(study())).toBeNull();
  const edge = study({ best: 2, notes: [
    { key: "autopilot", text: "an ideal autopilot steers every design; fly the result with the real controller" }, { key: "edge", text: "fins span ended at the lower end of its range, 30 mm" }, { key: "limits", text: "no design keeps all limits" },
  ] });
  expect(remarksOf(edge)).toEqual({ pressing: true, text: "Fins span ended at the end of the range. With more room there the design may get better. An ideal autopilot steers every design; fly the result with the real controller." });
  expect(remarksOf({ ...edge, best: 3 })!.pressing).toBe(false);
  expect(remarksOf(study({ notes: [{ key: "fixed", text: "the mass is the measured one" }] }))).toEqual({ pressing: true, text: "The mass is the measured one." });
  // Three fins are at the end of 3 to 6, and there is nothing to be said about that.
  const [span] = study().variables;
  expect(remarksOf(study({ variables: [{ ...span!, unit: "", low: 3, high: 6 }], designs: [design(0, 3, 1, 2)], best: 0 }))).toBeNull();
});

test("what no longer fits into a shorter tube is told", () => {
  const before = { length: 0.95, stations: { tube: [0, 0.8], wiring: [0.1, 0.7], battery: [0.42, 0.48], frame: [-0.02, 0.04] } as Record<string, [number, number]> };
  expect(sticksOut(before, before)).toBeNull();
  expect(sticksOut(before, { length: 0.6, stations: { ...before.stations, tube: [0, 0.45], wiring: [-0.075, 0.525] } })).toBe("Wiring no longer fits in: it reaches up to 75 mm past the end of this rocket.");
  expect(sticksOut(before, { length: 0.4, stations: { wiring: [-0.1, 0.5], battery: [0.38, 0.44] } })).toBe("Wiring and battery no longer fit in: they reach up to 100 mm past the end of this rocket.");
});

test("the best line holds for every demand, and climbs in steps with the rounds", () => {
  const all = study();
  const axes = axesOf(all);
  // Asking for more stability never gives more height.
  expect(bestLine(all, axes[0]!)).toEqual({ x: [2.2, 1.6, 1.55, 1.501, 0.9], y: [560, 607, 640, 661, 700] });
  expect(bestLine(all, axes[2]!)).toBeNull();
  expect(bestLine(all, axes.at(-1)!)).toEqual({ x: [0, 1, 1, 2, 2, 2], y: [607, 607, 640, 640, 661, 661] });
  const target = study({ objective: { name: "target_apogee", metric: "apogee", target: 600 } });
  expect(bestLine(target, axesOf(target).at(-1)!)).toEqual({ x: [0, 2], y: [607, 607] });
  expect(bestLine(target, axesOf(target)[0]!)).toBeNull();
});

test("a design as a vehicle has a name of its own", () => {
  const vehicle = { name: "Dart", stages: [{ parts: [{ span: 0.06 }] }] } as unknown as VehicleSpec;
  const best = vehicleOf({ vehicle, name: "Dart, highest apogee" }, study(), 3);
  expect(best).toMatchObject({ name: "Dart, highest apogee", stages: [{ parts: [{ span: 0.045 }] }] });
  expect([vehicleOf({ vehicle, name: "fins" }, study(), 1).name, vehicle.stages[0]!.parts[0]]).toEqual(["Dart, fins, design 1", { span: 0.06 }]);
});

test("numbers that are compared have the same decimals", () => {
  const mm = { unit: "m", display_unit: "mm", display_scale: 1000 };
  expect([alike([0.06, 0.0425], mm, 3), alike([0.09, 0.05], mm, 3), alike([3, 5], {}, 3), alike([607.25, undefined], { unit: "m" }, 3)]).toEqual([["60.0 mm", "42.5 mm"], ["90 mm", "50 mm"], ["3", "5"], ["607 m", "—"]]);
});

test("a study in a list of runs", () => {
  expect(plain(summaryText({ metrics: { apogee: { before: 607.2, after: 661.3 } }, usable: true }))).toBe("Apogee 607 to 661 m");
  expect(summaryText({ metrics: { mass: { before: null, after: 0.1882 } }, usable: false })).toBe("Liftoff mass 188 g, limits missed");
  expect(summaryText({ finished: "stopped" })).toBe("");
});
