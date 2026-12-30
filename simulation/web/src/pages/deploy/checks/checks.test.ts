import { expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { FirmwareCheck, NetworkCost, PolicyExport } from "../../../api/types";
import type { Policy } from "../../../domain/training";
import { flightOf } from "../../../test/flight";
import type { Summary } from "../batch/releases";
import type { Board } from "../board";
import type { Rehearsal } from "../data";
import { checksOf, verdictOn, type Check, type Evidence } from "./checks";

const RAD = Math.PI / 180;
const VEHICLE = { name: "Atlas", avionics: { control_rate: 100 }, stages: [{ motors: [{ gimbal: { limit_deg: 5 } }], parts: [] }] } as unknown as VehicleSpec;
const COST: NetworkCost = { flash: 22_200, ram: 19_700, time: 90e-6, load: 0.009 } as NetworkCost;
const HEADER = { inputs: ["attitude_error.x", "attitude_error.y", "body_rate.x", "previous_action.x"], obstacle: null } as unknown as Policy["header"];
const REPORT = {
  target: "cpp", rate: 100, tolerance_deg: 0.01, cost: COST, notes: [],
  parity: { flights: { largest_deg: 3e-6, states: 21_760, sequences: 64 }, random: { largest_deg: 5e-6, states: 20_480, sequences: 512 } },
} as unknown as PolicyExport["report"];

type Side = FirmwareCheck["answers"][number]["toward"];
const answers = (turns: Partial<Record<Side, number>>): FirmwareCheck["answers"] => (Object.keys(turns) as Side[]).map((toward) => ({ toward, lean_deg: 3, x_deg: -2.5, y_deg: 0, turn: turns[toward]! }));
const FIRMWARE: FirmwareCheck = { launch: { time: 0.3, weakest_thrust: 0.5, problem: null }, answers: answers({ "+x": -3.5, "-x": -3.6, "+y": -3.5, "-y": -3.6 }), linkage: null, mount: null };
const BATCH: Summary = { count: 100, never: 0, early: 0, atBurnout: 0, fast: 0, lost: 0, fastest: 12, delay: { min: 0.02, max: 0.4 } };

/** A burn of 3 s, steered from 0.3 s on with `nozzle` degrees, 2 degrees off vertical at most. */
function rehearsal({ nozzle = 2, top = 5.2 }: { nozzle?: number; top?: number } = {}): Rehearsal {
  const time = Array.from({ length: 101 }, (_, i) => i / 10);
  const about = time.map((t) => [t >= 0.3 && t < 3 ? nozzle * RAD : 0, 0]);
  const flight = flightOf({
    time,
    channels: { speed: time.map((t) => (t < 3 ? 10 * t : Math.abs(30 - 15 * (t - 3)))), gimbal: about, gimbal_command: about },
    events: [["liftoff", 0.15], ["burnout", 3], ["apogee", 5], ["flight_computer", 0, "ARMED"], ["flight_computer", 0.3, "BOOST"], ["flight_computer", 3.15, "COAST"], ["flight_computer", top, "APOGEE"], ["release", top], ["deploy", top], ["landing", 10]],
    summary: { max_tilt: 2 * RAD },
  });
  return { conditions: {} as Rehearsal["conditions"], flown: { flight, vehicle: VEHICLE, mission: { guidance: { type: "vertical" }, controller: { type: "firmware" } } as Rehearsal["flown"]["mission"] } };
}

const board = (estimator: string | null, spec = VEHICLE, open = true) =>
  ({ controller: { type: "firmware", policy: estimator && "run" }, policy: estimator && { training: { estimator: { type: estimator }, vehicle: VEHICLE } }, rocket: { spec, open } }) as unknown as Board;

const evidence = (more: Partial<Evidence> = {}): Evidence => ({
  board: board("mahony"), network: HEADER, report: REPORT, firmware: FIRMWARE, loop: new Error("not analysed"), changes: [], rehearsal: rehearsal(), batch: BATCH, flying: { one: false, many: false }, ...more,
});
const lines = (more: Partial<Evidence> = {}) => new Map(checksOf(evidence(more)).flatMap((group) => group.checks).map((check): [string, Check] => [check.id, check]));
const states = (more: Partial<Evidence> = {}) => Object.fromEntries([...lines(more)].map(([id, { state }]) => [id, state]));

test("every line says what it rests on, and what nobody has looked at is not fine", () => {
  const found = lines();
  expect(Object.fromEntries([...found].map(([id, { state }]) => [id, state]))).toEqual({
    signals: "fine", same: "fine", fits: "fine", rate: "fine", rocket: "fine", filter: "fine", direction: "fine", stability: "open", launch: "fine", nozzle: "fine", release: "fine", spread: "fine", bench: "open",
  });
  expect(found.get("signals")!.text).toBe("Tilt, turning rate and last command: the board has all of them.");
  expect(found.get("same")!.text).toBe("The nozzle angles differ by less than 0.001°, on 21,760 readings from 64 simulated flights and 20,480 random ones.");
  expect(found.get("stability")!.text).toBe("Not analysed.");
  expect(found.get("nozzle")!.text).toContain("Up to 2° of the 5° there are, in the 2.7 s for which it steers.");
  expect(found.get("launch")!.text).toContain("still with half the thrust");
});

test("the PID of the firmware needs no lines about a policy", () => {
  expect([...lines({ board: board(null), network: null, report: null }).keys()]).toEqual(["direction", "stability", "launch", "nozzle", "release", "spread", "bench"]);
});

test("what is under way or has not been asked for is told apart from what was refused", () => {
  const open = { rehearsal: null, batch: null };
  expect(states({ ...open, firmware: null })).toMatchObject({ direction: "working", launch: "working", nozzle: "open", release: "open", spread: "open" });
  expect(states({ ...open, flying: { one: true, many: true } })).toMatchObject({ nozzle: "working", release: "working", spread: "working" });
  expect(lines({ rehearsal: new Error("the compiler failed") }).get("release")).toMatchObject({ state: "open", text: "The compiler failed." });
  expect(lines({ report: { ...REPORT, parity: null } }).get("same")).toMatchObject({ state: "open", text: expect.stringContaining("Install g++") });
});

test("a policy that the flight computer cannot run is only that", () => {
  const groups = checksOf(evidence({ network: { ...HEADER, obstacle: "the policy sees velocity" } }));
  expect(groups.flatMap((g) => g.checks)).toHaveLength(1);
  expect(verdictOn(groups)).toMatchObject({ tone: "danger", title: "Not ready to fly", text: "Signals: the policy sees velocity." });
});

test("a firmware that cannot drive the mount says so, and only then", () => {
  const checks = (mount: string | null) => lines({ board: board("mahony", VEHICLE), firmware: { ...FIRMWARE, mount } });
  expect(checks(null).has("mount")).toBe(false);
  expect(checks("It only knows x and y.").get("mount")).toMatchObject({ state: "look", grave: true, text: "It only knows x and y." });
});

test("what the design knows about the linkage goes to the board, in a line to copy", () => {
  const spec = { ...VEHICLE, stages: [{ motors: [{ gimbal: { limit_deg: 5, zero_deg: [0.5, -0.3], travel: [1.12, 1] } }], parts: [] }] } as unknown as VehicleSpec;
  const line = { file: "servos.h", line: 52, old: "  AxisCal cal_x_{}, cal_y_{};", new: "  AxisCal cal_x_{92.68f, 5.357f, 1.0f}, cal_y_{91.80f, 6.000f, 1.0f};" };
  expect(lines({ board: board("mahony", spec), firmware: { ...FIRMWARE, linkage: line } }).get("linkage")).toMatchObject({
    state: "look", code: "AxisCal cal_x_{92.68f, 5.357f, 1.0f}, cal_y_{91.80f, 6.000f, 1.0f};",
    text: "By the design, the thrust leans 0.5° towards +x and 0.3° towards −y when it is told to stand in the middle and turns 12 % further in x than it is told to. The board can make up for that, with this as line 52 of servos.h. Once it does, set the linkage in the design back to a straight one, or it counts twice.",
  });
});

test("a nozzle that pushes the wrong way, or not alike, is found by what it does to the rocket", () => {
  const direction = (turns: Partial<Record<Side, number>>) => lines({ firmware: { ...FIRMWARE, answers: answers(turns) } }).get("direction")!;
  expect(direction({ "+x": -3.5, "-x": 0.4 })).toMatchObject({ state: "look", grave: true, text: "A rocket that leans 3° towards −x is turned further over, not back." });
  expect(direction({ "+x": -6.2, "-x": -2.3 })).toMatchObject({ state: "look", text: expect.stringMatching(/not alike: with 132 °\/s² from −x and 355 °\/s² from \+x/) });
  expect(direction({ "+x": -6.2, "-x": -2.3 }).grave).toBeUndefined();
});

test("training under other conditions than on board has to prove itself in a rehearsal", () => {
  expect(lines({ board: board("noisy"), rehearsal: null }).get("filter")).toMatchObject({ state: "open", text: expect.stringContaining("the exact attitude and a noisy gyro") });
  expect(lines({ board: board("noisy") }).get("filter")).toMatchObject({ state: "fine", text: expect.stringContaining("within 2°") });
  expect(lines({ board: board("mahony", { ...VEHICLE, avionics: { control_rate: 200 } } as unknown as VehicleSpec) }).get("rate")!.state).toBe("look");
  expect(lines({ board: board("mahony", VEHICLE, false) }).get("rocket")).toMatchObject({ state: "look", text: expect.stringContaining("not the design that is open") });
  expect(lines({ changes: [{ path: "vehicle.x", name: "nose: length", before: "0.1", after: "0.2" }] }).get("rocket")!.text).toContain("has changed since it was trained on: nose: length 0.2.");
});

test("a nozzle at its limits and a parachute at the wrong time", () => {
  expect(lines({ rehearsal: rehearsal({ nozzle: 5 }) }).get("nozzle")).toMatchObject({ state: "look", text: expect.stringContaining("At its limit of 5° for 2.7 of the 2.7 s") });
  expect(lines({ rehearsal: rehearsal({ top: 3.5 }) }).get("release")).toMatchObject({ state: "look", grave: true, text: expect.stringMatching(/^1.5 s too early\. .*23 m\/s/) });
  expect(lines({ batch: { ...BATCH, fast: 50, early: 50, atBurnout: 50, fastest: 33 } }).get("spread")).toMatchObject({ state: "look", grave: true, text: expect.stringContaining("in 50 of 100 flights") });
});

test("the verdict names the worst first and never claims more than was checked", () => {
  const verdict = (more: Partial<Evidence> = {}) => verdictOn(checksOf(evidence(more)));
  expect(verdict()).toEqual({ tone: "neutral", title: "Nothing speaks against it so far", text: "One line is not checked yet." });
  expect(verdict({ rehearsal: null, batch: null })).toMatchObject({ text: "Four lines are not checked yet." });
  expect(verdict({ firmware: null })).toEqual({ tone: "accent", title: "Checking", text: "Two lines to go." });
  expect(verdict({ board: board("mahony", VEHICLE, false) })).toMatchObject({ tone: "warn", title: "One thing to look at", text: "Rocket. One line is not checked yet." });
  expect(verdict({ firmware: { ...FIRMWARE, answers: answers({ "+x": 1 }) }, batch: { ...BATCH, never: 3 } })).toMatchObject({ tone: "danger", text: "Look at direction of the nozzle and release in other flights. One line is not checked yet." });
  expect(verdict({ rehearsal: rehearsal({ top: 3.5 }), loop: null }).text).toBe("Release of the parachute: 1.5 s too early.");
  const all = checksOf(evidence()).map((group) => ({ ...group, checks: group.checks.map((check) => (check.id === "stability" ? { ...check, state: "fine" as const } : check)) }));
  expect(verdictOn(all)).toEqual({ tone: "ok", title: "Nothing speaks against it in the simulator", text: "Next comes the bench." });
});
