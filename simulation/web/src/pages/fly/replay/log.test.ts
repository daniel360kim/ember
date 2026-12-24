import { expect, test } from "vitest";
import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import { flightOf } from "../../../test/flight";
import { factsOf, outcomeOf, type Flown } from "./facts";
import { headlineOf } from "./headline";
import { logOf } from "./log";
import { paceOf } from "./pace";

const DEG = Math.PI / 180;

const vehicle = {
  name: "Atlas",
  stages: [{ name: "sustainer", body: [], parts: [{ type: "parachute", name: "main chute", diameter: 0.76 }], motors: [{ name: "main", gimbal: { limit_deg: 5 } }] }],
} as unknown as VehicleSpec;
const mission = (controller: string, guidance: string) => ({ controller: { type: controller }, guidance: { type: guidance }, launch: { mode: "rail" } }) as unknown as MissionSpec;

/** Ten samples a second: a burn of 3 s, the top at 5 s, a landing at 10 s. */
function flown({ controller = "pid", command = () => 0, alpha = () => 0, wind = 0, sink = 5, chute = true, margins = -2, stability = margins, lost = false, computer = [], opens = 5.5, guidance = "vertical", astray = 0.001 }: {
  controller?: string; command?: (t: number) => number; alpha?: (t: number) => number; wind?: number; sink?: number; chute?: boolean; margins?: number; stability?: number; lost?: boolean;
  computer?: [string, number, string?][]; opens?: number; guidance?: string; astray?: number;
} = {}): Flown {
  const time = Array.from({ length: 101 }, (_, i) => i / 10);
  const speed = time.map((t) => (t <= 3 ? 10 * t : t <= 5 ? 30 - 13 * (t - 3) : sink));
  const steering = { gimbal: time.map((t) => [0.9 * command(t), 0]), gimbal_command: time.map((t) => [command(t), 0]), attitude_error: time.map((t) => (t <= 3 ? 0.01 : 1)), nav_tilt_error: time.map(() => astray), nav_attitude_error: time.map(() => 0.05) };
  const flight = flightOf({
    time,
    channels: {
      altitude: time.map((t) => Math.max(0, t <= 5 ? 12 * t : 60 - 12 * (t - 5))), speed, vertical_speed: speed.map((v, i) => (time[i]! > 5 ? -v : v)), tilt: time.map(() => 0.1),
      alpha: time.map(alpha), dynamic_pressure: speed.map((v) => 0.6 * v * v), load_factor: time.map(() => 10), wind: time.map(() => [wind, 0, 0]), stability: time.map(() => stability), ...(controller !== "none" && steering),
    },
    events: [
      ...computer, ["ignition", 0, "main"], ["liftoff", 0.1], ["rail_exit", 0.8], ["max_q", 3], ["max_speed", 3], ...(lost ? ([["lost_control", 2]] as [string, number][]) : []), ["burnout", 3.01, "main"], ["apogee", 5],
      ...(chute ? ([["deploy", opens, "main chute"]] as [string, number, string][]) : []), ["landing", 10],
    ],
    summary: { apogee: 60, apogee_time: 5, max_speed: 30, max_mach: 0.09, max_tilt: 0.02, min_stability: margins, rail_exit_speed: 8, landing_speed: sink, landing_east: 40, landing_north: 0, drift: 40 },
  });
  return { flight, vehicle, mission: mission(controller, guidance) };
}

const read = (f: Flown) => logOf(f, factsOf(f));
const entry = (f: Flown, title: string) => read(f).find((e) => e.title.startsWith(title));

test("tells a flight as it happened, with neighbouring events in one line", () => {
  const log = read(flown());
  expect(log.map((e) => e.title)).toEqual(["Ignition", "Liftoff", "Leaves the rail or rod", "Burnout at top speed", "Apogee", "Main chute opens", "Lands"]);
  expect(log.map((e) => e.remark).filter(Boolean)).toEqual(["Never more than 1.1° off vertical until here.", "40 m E of the pad."]);
});

test("the largest tilt is the one that every other place shows, and what the nose missed has a name of its own", () => {
  const upright = flown();
  const figure = (f: Flown, id: string) => headlineOf(f, factsOf(f)).find((x) => x.id === id);
  expect(figure(upright, "max_tilt")).toMatchObject({ label: "Max tilt", value: "1.1" });
  expect(figure(upright, "attitude_error")).toBeUndefined();
  const leaning = flown({ guidance: "launch_attitude" });
  expect(figure(leaning, "max_tilt")).toMatchObject({ label: "Max tilt", value: "1.1" });
  expect(figure(leaning, "attitude_error")).toMatchObject({ label: "Attitude error", value: "0.57" });
  expect(entry(leaning, "Burnout")!.remark).toBe("Never more than 0.57° off its reference until here.");
});

test("heights are those of a rocket in the air", () => {
  const standing = flown();
  for (const event of standing.flight.events) event.altitude = ["ignition", "liftoff", "landing"].includes(event.name) ? 1.25 : 60;
  expect(read(standing).filter((e) => e.altitude === null).map((e) => e.title)).toEqual(["Ignition", "Liftoff", "Lands"]);
});

test("a filter that has lost the heading steers no worse", () => {
  expect(entry(flown(), "Burnout")!.remark).toBe("Never more than 1.1° off vertical until here."); // it is 2.9° off, but in roll
  expect(entry(flown({ astray: 0.03 }), "Burnout")!.remark).toBe("Never more than 1.1° off vertical until here. The attitude filter is 1.7° off by now, and the rocket follows the filter.");
});

/** The states of the flight computer until it releases the parachute, which it does a millisecond after it believes to be at the top. */
const believing = (top: number): [string, number, string?][] => [
  ["flight_computer", 0, "ARMED"], ["flight_computer", 0.3, "BOOST"], ["flight_computer", 3.169, "COAST"], ["flight_computer", top, "APOGEE"], ["flight_computer", top + 0.001, "DESCENT"], ["release", top + 0.001],
];

test("what the flight computer believes stands next to what happened", () => {
  const log = read(flown({ controller: "firmware", computer: believing(5.3) }));
  expect(log.map((e) => e.title)).toEqual([
    "Ignition", "Liftoff", "Flight computer notices the launch", "Leaves the rail or rod", "Burnout at top speed", "Flight computer notices the burnout", "Apogee",
    "Flight computer notices the apogee and releases the parachute", "Main chute opens", "Lands",
  ]);
  expect(log.filter((e) => e.title.startsWith("Flight computer")).every((e) => !e.remark && !e.short)).toBe(true);
});

test("a flight computer that takes the burnout for the apogee", () => {
  const f = flown({ controller: "firmware", computer: believing(3.17), opens: 3.2 });
  expect(entry(f, "Flight computer notices the burnout")!.title).toBe("Flight computer notices the burnout");
  expect(entry(f, "Flight computer takes")).toMatchObject({
    title: "Flight computer takes this for the apogee and releases the parachute", remark: "1.8 s too early, at 29 m/s.", tone: "danger", short: "taken for apogee",
  });
  expect(entry(f, "Main chute")).toMatchObject({ remark: "Opens at 27 m/s, 1.8 s before the apogee. A thin canopy may tear from 15 m/s on.", tone: "warn" });
  const late = flown({ controller: "firmware", computer: [...believing(7.2).slice(0, 4), ["release", 7.6]] });
  expect(entry(late, "Flight computer notices the apogee")).toMatchObject({ title: "Flight computer notices the apogee", remark: "2.2 s late.", tone: "warn" });
  expect(entry(late, "Flight computer releases")).toMatchObject({ time: 7.6 });
});

test("a slow start in the wind", () => {
  expect(entry(flown({ wind: 1 }), "Leaves")?.remark).toBeUndefined();
  expect(entry(flown({ wind: 4 }), "Leaves")).toMatchObject({ remark: "Slow in this wind: the air meets it 27° off its axis, and only the gimbal holds it straight.", tone: "warn" });
  expect(entry(flown({ controller: "none", margins: 2 }), "Leaves")?.remark).toBe("Slow. Fins need about 13 m/s to hold it straight.");
});

test("a nozzle at its limit, for how long and since when", () => {
  const facts = factsOf(flown({ command: (t) => (t >= 1 && t < 1.4 ? 5 * DEG : 0.01) }));
  expect(facts.nozzle!.atLimit).toBeCloseTo(0.4);
  expect(facts.nozzle!.since).toBe(1);
  expect(facts.nozzle!.largest).toBeCloseTo(5 * DEG);
  // Controllers may ask for more than there is, and a nozzle whose zero is off turns further to one side. It is still the whole travel.
  expect(factsOf(flown({ command: (t) => (t >= 1 && t < 1.4 ? 7 * DEG : 0.01) })).nozzle!.largest).toBeCloseTo(5 * DEG);
  const f = flown({ command: (t) => (t >= 1 && t < 1.4 ? 5 * DEG : 0.01) });
  expect(entry(f, "Nozzle at its limit")).toMatchObject({ time: 1, tone: "warn" });
  // What it does after burnout moves nothing.
  expect(factsOf(flown({ command: (t) => (t > 3.2 ? 5 * DEG : 0) })).nozzle!.since).toBeNull();
});

test("a nozzle that swings from limit to limit is a loop out of hand", () => {
  const swinging = flown({ lost: true, command: (t) => (t > 1 ? 5 * DEG * (Math.floor(t * 5) % 2 ? 1 : -1) : 0) });
  expect(factsOf(swinging).nozzle!.swings).toBeGreaterThan(5);
  expect(entry(swinging, "Nozzle at its limit")!.remark).toContain("the control loop is unstable");
  expect(entry(swinging, "Loses control")!.remark).toContain("from limit to limit");
  // Once there and back is what a gust can do.
  expect(factsOf(flown({ command: (t) => (t >= 1 && t < 1.2 ? 5 * DEG : t >= 1.5 && t < 1.7 ? -5 * DEG : 0) })).nozzle!.swings).toBe(1);
});

test("tumbling after burnout is normal without fins and a fault with them", () => {
  const sideways = (t: number) => (t > 3.5 ? 60 * DEG : 0);
  expect(entry(flown({ alpha: sideways }), "Tumbles")).toMatchObject({ tone: "neutral" });
  expect(entry(flown({ alpha: sideways }), "Tumbles")!.time).toBeCloseTo(3.6);
  expect(entry(flown({ alpha: sideways, controller: "none", margins: 1.5 }), "Turns sideways")).toMatchObject({ tone: "warn" });
  // One with fins that had no rod to start from was unstable at first, in the wind from its side.
  expect(entry(flown({ alpha: sideways, controller: "none", margins: -1.2, stability: 1.5 }), "Turns sideways")).toBeDefined();
  expect(entry(flown({ alpha: (t) => (t > 5 ? 2 : 0) }), "Tumbles")).toBeUndefined(); // under the canopy
});

test("a hard landing comes with the canopy it takes", () => {
  expect(entry(flown({ sink: 6.5 }), "Lands")).toMatchObject({ tone: "warn", remark: "40 m E of the pad. Sinks at 6.5 m/s, where 4 to 5.5 are usual. 0.99 m of canopy instead of 0.76 m would bring it to 5." });
  expect(entry(flown({ sink: 5.54 }), "Lands")!.remark).toBe("40 m E of the pad."); // 5.5 to everybody who reads it
  expect(entry(flown({ sink: 9 }), "Lands")).toMatchObject({ tone: "danger" });
  expect(entry(flown({ chute: false }), "Lands")).toMatchObject({ tone: "danger", remark: "No parachute is open. 40 m E of the pad." });
  expect(entry(flown({ chute: false, sink: 1.2 }), "Lands")).toMatchObject({ tone: "ok", remark: "Softly, on its motor. 40 m E of the pad." });
});

test("why control was lost", () => {
  expect(entry(flown({ lost: true, command: () => 5 * DEG }), "Loses control")!.remark).toContain("at its limit");
  expect(entry(flown({ lost: true }), "Loses control")!.remark).toContain("still had room");
  expect(entry(flown({ lost: true, controller: "none" }), "Loses control")!.remark).toContain("Nothing steers it");
});

test("outcomes are those of the server", () => {
  const at = (speed: number, ...names: string[]) => outcomeOf(names.map((name) => ({ name, time: 0, altitude: 0, speed, detail: "" })));
  const of = (...names: string[]) => at(20, ...names);
  expect(at(1.5, "landing")).toBe("landed");
  expect([of("landing", "deploy"), of("landing"), of("lost_control", "landing", "deploy"), of("apogee"), of("timeout")]).toEqual(["landed", "ballistic", "lost_control", "ended", "timeout"]);
});

test("the headline of a steered flight is about steering, that of another about stability", () => {
  const ids = (f: Flown) => headlineOf(f, factsOf(f)).map((x) => x.id);
  expect(ids(flown())).toEqual(["apogee", "max_speed", "rail_exit_speed", "max_tilt", "nozzle", "landing_speed", "drift"]);
  expect(ids(flown({ controller: "none", margins: 2 }))).toContain("min_stability");
  const torn = flown();
  Object.assign(torn.flight.summary, { deployment_speed: 28, deployment_delay: -1.32 });
  expect(headlineOf(torn, factsOf(torn)).find((x) => x.id === "deployment_speed")).toMatchObject({ value: "28", beside: "1.3 s early", status: "warn" });
  const apogee = headlineOf(flown(), factsOf(flown()))[0];
  expect(apogee).toMatchObject({ value: "60", unit: "m", beside: "at 5 s" });
});

test("plays the burn slowly and a long descent quickly", () => {
  const f = flown();
  const pace = paceOf(f.flight, factsOf(f));
  expect(pace(1)).toBe(0.4);
  expect(pace(3.5)).toBe(1);
  const long = flightOf({ time: [0, 100, 400], events: [["burnout", 4], ["apogee", 26], ["deploy", 27, "drogue"]] });
  const quick = paceOf(long, { burnout: 4, apogee: 26 } as ReturnType<typeof factsOf>);
  expect(quick(28)).toBe(1);
  expect(quick(200)).toBeGreaterThan(30);
  expect(quick(399)).toBe(1);
});
