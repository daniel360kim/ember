import { expect, test } from "vitest";
import { flightOf } from "../../../test/flight";
import { believedStretches, findingsOf, flownStretches, verdictOf } from "./states";

type Event = [string, number, string?];

/** Ten samples a second: a burn of 3 s, the top at 5 s, a landing at 20 s, watched until 28 s. */
function flown({ boost = 0.3, coast = 3.15, top = 5.2, landed = 25, opens = true, guide = true }: { boost?: number | null; coast?: number; top?: number | null; landed?: number | null; opens?: boolean; guide?: boolean } = {}) {
  const time = Array.from({ length: 281 }, (_, i) => i / 10);
  const states: Event[] = [["flight_computer", 0, "ARMED"]];
  if (boost !== null) states.push(["flight_computer", boost, "BOOST"], ["flight_computer", coast, "COAST"]);
  if (top !== null) states.push(["flight_computer", top, "APOGEE"], ["flight_computer", top + 0.01, "DESCENT"], ["release", top + 0.01]);
  if (top !== null && opens) states.push(["deploy", top + 0.01, "main chute"]);
  if (landed !== null) states.push(["flight_computer", landed, "LANDED"]);
  return flightOf({
    time, channels: { speed: time.map((t) => (t < 3 ? 10 * t : t < 5 ? 30 - 13 * (t - 3) : 6)) },
    events: [["ignition", 0, "main"], ["liftoff", 0.15], ...(guide ? ([["rail_exit", 0.6]] as Event[]) : []), ["burnout", 3, "main"], ["apogee", 5], ["landing", 20], ...states],
  });
}

const parts = (stretches: ReturnType<typeof flownStretches>) => stretches.map(({ name, from, to }) => [name, from, to]);

test("the parts of a flight, as flown and as believed", () => {
  expect(parts(flownStretches(flown()))).toEqual([
    ["On the pad", 0, 0.15], ["Motor burns", 0.15, 3], ["Coasts", 3, 5], ["Falls", 5, 5.21], ["Under the canopy", 5.21, 20], ["On the ground", 20, 28],
  ]);
  // APOGEE is over in no time, and no part of the flight.
  expect(parts(believedStretches(flown()))).toEqual([["ARMED", 0, 0.3], ["BOOST", 0.3, 3.15], ["COAST", 3.15, 5.21], ["DESCENT", 5.21, 25], ["LANDED", 25, 28]]);
  expect(parts(believedStretches(flown({ boost: null, top: null, landed: null })))).toEqual([["ARMED", 0, 28]]);
  // The recording ends with the touchdown, but the flight computer is watched until it has noticed.
  const cut = flightOf({ time: [0, 10, 20], events: [["liftoff", 0.15], ["landing", 20], ["flight_computer", 0, "ARMED"], ["flight_computer", 0.3, "BOOST"], ["flight_computer", 25, "LANDED"]] });
  expect([parts(flownStretches(cut)).at(-1), parts(believedStretches(cut)).at(-1)]).toEqual([["On the ground", 20, 26], ["LANDED", 25, 26]]);
  // A canopy that opens on the way up ends the coasting; the top comes under it.
  expect(parts(flownStretches(flown({ top: 4 }))).slice(1, 4)).toEqual([["Motor burns", 0.15, 3], ["Coasts", 3, 4.01], ["Under the canopy", 4.01, 20]]);
});

test("a flight computer that is right", () => {
  const findings = findingsOf(flown());
  expect(findings.map((f) => [f.event, f.lag, f.tone])).toEqual([["launch", "0.15 s later", "ok"], ["burnout", "0.15 s later", "ok"], ["top", "0.2 s later", "ok"], ["landing", "5 s later", "ok"]]);
  expect(findings[0]!.remark).toContain("0.3 s before it leaves the rail or rod");
  expect(verdictOf(flown(), findings)).toEqual({ tone: "ok", title: "Every state comes in its time", text: "Launch, burnout and top are noticed 0.15 s, 0.15 s and 0.2 s later." });
});

test("what goes wrong is said, the worst first", () => {
  // At 4 s it still climbs at 17 m/s.
  const early = findingsOf(flown({ top: 4 }));
  expect(early[2]).toMatchObject({ lag: "1 s too early", tone: "danger", remark: expect.stringContaining("at 17 m/s") });
  expect(verdictOf(flown({ top: 4 }), early)).toMatchObject({ tone: "danger", title: "The parachute comes at the wrong time", text: expect.stringMatching(/^1 s too early\. .*at 17 m\/s/) });

  expect(early[2]!.remark).toMatch(/^It releases/);
  expect(findingsOf(flown({ top: 3.151 }))[2]!).toMatchObject({ tone: "danger", remark: expect.stringMatching(/^It believes to be past the top as soon as the motor is out, and releases/) });

  const late = findingsOf(flown({ boost: 1.15, guide: false }))[0]!;
  expect([late.tone, late.lag]).toEqual(["warn", "1 s later"]);
  expect(late.remark).toContain("nothing steers it");
  expect(findingsOf(flown({ boost: 0.75 }))[0]!.tone).toBe("ok"); // 0.15 s after the rod
  expect(findingsOf(flown({ coast: 2 }))[1]!).toMatchObject({ tone: "warn", lag: "1 s too early" });

  const asleep = findingsOf(flown({ boost: null, top: null, landed: null }));
  expect(asleep.map((f) => [f.tone, f.noticed])).toEqual([["danger", null], ["neutral", null], ["danger", null], ["neutral", null]]);
  expect(verdictOf(flown({ boost: null, top: null, landed: null }), asleep)).toMatchObject({ title: "The launch goes unnoticed", text: "Never noticed: the nozzle stays centred and the parachute stowed." });

  const fallen = flightOf({ time: [0, 1, 2], events: [["liftoff", 0.15], ["rail_exit", 0.6], ["flight_computer", 0, "ARMED"], ["flight_computer", 1.4, "BOOST"], ["lost_control", 2]] });
  const { title, text } = verdictOf(fallen, findingsOf(fallen));
  expect([title, text]).toEqual(["The rocket falls over while the motor burns", expect.stringMatching(/below the horizon 2 s after the ignition\. The launch is noticed 1\.\d s later\. Until here nothing steers it/)]);
});
