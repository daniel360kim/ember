import type { ControllerSpec, FirmwareCheck, LoopAnalysis, PolicyExport } from "../../../api/types";
import { changesText, type Change } from "../../../domain/changes";
import { differenceText, worstDifference } from "../../../domain/exports";
import { FEATURES, inputsByFeature, sizeProblem } from "../../../domain/network";
import { HARMLESS, verdictOf as stabilityOf } from "../../../domain/stability";
import type { Policy, Training } from "../../../domain/training";
import { formatFixed, formatNumber, plural, sentence } from "../../../lib/format";
import type { Tone } from "../../../ui";
import { factsOf } from "../../fly/replay/facts";
import { verdictOf as batchVerdict, type Summary } from "../batch/releases";
import type { Board } from "../board";
import type { Rehearsal } from "../data";
import { findingsOf } from "../rehearsal/states";

/** What was found out about a flight computer with this on board, line by line. Nothing is said that nobody has looked at. */

/** Fine, look at this, not checked, or being checked at the moment. */
export type CheckState = "fine" | "look" | "open" | "working";

/** The view that shows more, or that finds out. */
export type CheckView = "code" | "flight" | "flights";

export interface Check {
  id: string;
  /** What it is about. */
  title: string;
  state: CheckState;
  /** What was found, or what would tell. */
  text: string;
  /** Numbers for those who want to know. */
  detail?: string;
  /** A line of code that mends it. */
  code?: string;
  /** To be looked at because the rocket would be lost, and not just because it could do better. */
  grave?: boolean;
  view?: CheckView;
}

export interface CheckGroup {
  title: string;
  checks: Check[];
}

/** An answer of the server, why there is none, or null while it is on its way. */
export type Found<T> = T | Error | null;

export interface Evidence {
  board: Board;
  network: Found<Policy["header"]>;
  report: Found<PolicyExport["report"]>;
  firmware: Found<FirmwareCheck>;
  loop: Found<LoopAnalysis>;
  /** What is different about the rocket since the policy was trained on it. */
  changes: readonly Change[];
  /** Null while nobody has asked for one. */
  rehearsal: Found<Rehearsal>;
  batch: Found<Summary>;
  /** Under way at the moment. */
  flying: { one: boolean; many: boolean };
}

type Finding = Omit<Check, "id" | "title" | "view">;

export function checksOf(evidence: Evidence): CheckGroup[] {
  const { board, network, report, firmware, loop } = evidence;
  const line = (id: string, title: string, finding: Finding, view?: CheckView): Check => ({ id, title, ...finding, ...(view && { view }) });
  const code = board.policy ? [line("signals", "Signals", known(network, signals))] : [];
  // Of a policy that cannot run there, nothing else is worth knowing.
  if (code[0]?.grave) return [{ title: "The code", checks: code }];
  if (code.length > 0) {
    code.push(line("same", "Same as the network", known(report, same), "code"), line("fits", "Size and speed", known(report, fits)), line("rate", "Control rate", known(report, (value) => rate(value, board))));
  }
  return [
    ...(code.length > 0 ? [{ title: "The code", checks: code }] : []),
    {
      title: "In its rocket",
      checks: [
        ...(board.policy ? [line("rocket", "Rocket", rocket(evidence)), line("filter", "Attitude filter", filter(evidence), board.policy.training.estimator.type === "mahony" ? undefined : "flight")] : []),
        ...(firmware && "mount" in firmware && firmware.mount ? [line("mount", "Mount", { state: "look", grave: true, text: firmware.mount })] : []),
        line("direction", "Direction of the nozzle", known(firmware, direction)),
        ...(firmware && "linkage" in firmware && firmware.linkage ? [line("linkage", "Linkage", linkage(firmware.linkage, board))] : []),
        line("stability", "Stability", known(loop, (value) => stability(value, board))),
        line("launch", "Launch detection", known(firmware, launch)),
      ],
    },
    {
      title: "In flight",
      checks: [
        line("nozzle", "Travel of the nozzle", inRehearsal(evidence, nozzle, "A rehearsal tells for how long it is at its limits."), "flight"),
        line("release", "Release of the parachute", inRehearsal(evidence, release, "A rehearsal tells how far from the top that is."), "flight"),
        line("spread", "Release in other flights", spread(evidence), "flights"),
      ],
    },
    { title: "On the bench", checks: [board.policy ? line(BENCH, "Servos, sensors and timing", bench(", how the sensors sit and how long a run of the network takes")) : line(BENCH, "Servos and sensors", bench(" and how the sensors sit"))] },
  ];
}

/** Stays open whatever is computed. */
const BENCH = "bench";
const bench = (more: string): Finding => ({ state: "open", text: `Nothing here talks to a board. Which way the servos turn the real nozzle${more} only show there.` });

/** What it comes to, the worst first. */
export function verdictOn(groups: readonly CheckGroup[]): { tone: Tone; title: string; text: string } {
  const checks = groups.flatMap((group) => group.checks).filter((check) => check.id !== BENCH);
  const those = (state: CheckState) => checks.filter((check) => check.state === state);
  const [look, open, working] = [those("look"), those("open"), those("working")];
  const grave = look.filter((check) => check.grave);
  const rest = open.length > 0 ? ` ${counted(open.length, "line")} ${open.length > 1 ? "are" : "is"} not checked yet.` : "";
  if (grave.length > 1) return { tone: "danger", title: "Not ready to fly", text: `Look at ${list(grave.map((check) => check.title.toLowerCase()))}.${rest}` };
  if (grave.length > 0) return { tone: "danger", title: "Not ready to fly", text: `${grave[0]!.title}: ${firstSentence(grave[0]!.text)}${rest}` };
  if (working.length > 0) return { tone: "accent", title: "Checking", text: `${counted(working.length, "line")} to go.` };
  if (look.length > 0) return { tone: "warn", title: `${counted(look.length, "thing")} to look at`, text: `${named(look)}.${rest}` };
  if (open.length > 0) return { tone: "neutral", title: "Nothing speaks against it so far", text: rest.trim() };
  return { tone: "ok", title: "Nothing speaks against it in the simulator", text: "Next comes the bench." };
}

const NUMBERS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];
const counted = (count: number, noun: string): string => `${NUMBERS[count] ?? count} ${noun}${count === 1 ? "" : "s"}`;
const list = (names: readonly string[]): string => (names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`);
const firstSentence = (text: string): string => (/^.*?\.(?= |$)/.exec(text)?.[0] ?? text).replace(/^[A-Z](?=[a-z ])/, (first) => first.toLowerCase());
/** "Attitude filter and stability" */
const named = (checks: readonly Check[]): string => sentence(list(checks.map((check) => check.title.toLowerCase())));

/** Judges what is known, and says so if it is not. */
function known<T>(found: Found<T>, judge: (value: T) => Finding): Finding {
  if (found === null) return { state: "working", text: "" };
  return found instanceof Error ? { state: "open", text: `${sentence(found.message).replace(/\.$/, "")}.` } : judge(found);
}

const RAD = Math.PI / 180;
const minus = (text: string): string => text.replace("-", "−");

// --- the code ----------------------------------------------------------------------------------------

/** Inputs that count from the launch. */
const TIMED = ["time", "burn_fraction"];

function signals({ inputs, obstacle }: Policy["header"]): Finding {
  if (obstacle) return { state: "look", grave: true, text: `${sentence(obstacle)}.` };
  const features = inputsByFeature(inputs).map(({ feature }) => feature);
  const clock = features.some((feature) => TIMED.includes(feature)) ? " Its clock starts when the launch is noticed, a little after the ignition." : "";
  return { state: "fine", text: `${sentence(list(features.map((feature) => (FEATURES[feature]?.name ?? feature).toLowerCase())))}: the board has ${features.length > 1 ? "all of them" : "it"}.${clock}` };
}

function same({ parity, tolerance_deg }: PolicyExport["report"]): Finding {
  const worst = worstDifference({ parity });
  if (!parity || worst === null) return { state: "open", text: "Without a C++ compiler on this machine nobody can compare the code with the network. Install g++ or clang++." };
  const { flights, random } = parity;
  const readings = [...(flights ? [`${plural(flights.states, "reading")} from ${plural(flights.sequences, "simulated flight")}`] : []), plural(random.states, flights ? "random one" : "random reading")];
  return { state: worst <= tolerance_deg ? "fine" : "look", grave: true, text: `The nozzle angles differ by ${differenceText(worst)}, on ${list(readings)}.` };
}

function fits({ cost }: PolicyExport["report"]): Finding {
  if (!cost) return { state: "open", text: "" };
  const [flash, ram] = [cost.flash / 1000, cost.ram / 1000].map((kilobytes) => `${formatNumber(kilobytes, 2)} kB`);
  const time = `${formatNumber(cost.time * 1e6, 2)} µs per run, ${formatNumber(100 * cost.load, 2)} % of the processor`;
  const size = `${flash} of 8 MB flash, ${ram} of 512 kB fast memory, and ${time}. Estimated for the Teensy 4.1, not measured on one.`;
  const problem = sizeProblem(cost);
  return problem ? { state: "look", grave: problem.fatal, text: `${problem.text} ${size}` } : { state: "fine", text: size };
}

function rate({ rate: trained }: PolicyExport["report"], { rocket: { spec } }: Board): Finding {
  const text = `Runs every ${formatNumber(1000 / trained, 3)} ms, as in its training.`;
  const own = spec.avionics.control_rate;
  if (Math.abs(own - trained) < 0.01 * trained) return { state: "fine", text };
  return { state: "look", text: `${text} The design of ${spec.name} says ${formatNumber(1000 / own, 3)} ms, which is not what the policy knows.` };
}

// --- in its rocket ---------------------------------------------------------------------------------------

function rocket({ board: { rocket: { spec, open }, policy }, changes }: Evidence): Finding {
  if (!open) return { state: "look", text: `${policy!.training.vehicle.name} is not the design that is open. Everything here is about that rocket as it was during the training.` };
  if (changes.length === 0) return { state: "fine", text: `${spec.name} is as it was when it was trained on.` };
  return { state: "look", text: `${spec.name} has changed since it was trained on: ${changesText(changes)}. Everything here is about the rocket as it is now.` };
}

/** deg; a rocket that never leans further is well held. */
const HELD = 5;

const LEARNED: Record<Training["estimator"]["type"], string> = { truth: "the exact attitude", noisy: "the exact attitude and a noisy gyro", mahony: "the Mahony filter of the board", ekf: "a Kalman filter" };

function filter({ board: { policy }, rehearsal, flying }: Evidence): Finding {
  const { type } = policy!.training.estimator;
  const text = `It learned with ${LEARNED[type]}.`;
  if (type === "mahony") return { state: "fine", text };
  return inRehearsal({ rehearsal, flying }, ({ flown }) => {
    const { outcome } = factsOf(flown);
    const tilt = (flown.flight.summary.max_tilt ?? 0) / RAD;
    const held = outcome !== "lost_control" && tilt <= HELD;
    const lean = `${formatNumber(tilt, 2)}°`;
    return { state: held ? "fine" : "look", grave: outcome === "lost_control", text: `${text} With the Mahony filter of the board it ${held ? `holds the rocket within ${lean}` : `lets the rocket lean by ${lean}`} in the rehearsal.` };
  }, `${text} The board has a Mahony filter. A rehearsal tells whether that matters.`);
}

/** One side may be held this much harder than another before it is worth a remark. */
const UNEVEN = 2;

/** Computed by the server with the firmware and the equations of motion: how fast a lean to each side comes back. */
function direction({ answers }: FirmwareCheck): Finding {
  const turns = answers.map(({ toward, turn }) => ({ toward: minus(toward), back: -turn / RAD }));
  const lean = `${formatNumber(answers[0]?.lean_deg)}°`;
  const detail = `Commands of the nozzle about x and y: ${answers.map((a) => `${signed(a.x_deg)}°, ${signed(a.y_deg)}° for a lean towards ${minus(a.toward)}`).join("; ")}`;
  const wrong = turns.filter(({ back }) => back <= 0);
  if (wrong.length > 0) return { state: "look", grave: true, detail, text: `A rocket that leans ${lean} towards ${list(wrong.map((t) => t.toward))} is turned further over, not back.` };
  const [weak, strong] = [turns.reduce((a, b) => (b.back < a.back ? b : a)), turns.reduce((a, b) => (b.back > a.back ? b : a))];
  const [least, most] = [formatNumber(weak.back, 2), formatNumber(strong.back, 2)];
  if (strong.back > UNEVEN * weak.back) return { state: "look", detail, text: `A lean of ${lean} is turned back on every side, but not alike: with ${least} °/s² from ${weak.toward} and ${most} °/s² from ${strong.toward}.` };
  return { state: "fine", detail, text: `In the middle of the burn a lean of ${lean} to any side is turned back, with ${least === most ? least : `${least} to ${most}`} °/s² by the equations of motion.` };
}

const AXES = ["x", "y"];

/** The vehicle file knows better than the board where the nozzle stands. Only one of them should. */
function linkage({ file, line, new: code }: NonNullable<FirmwareCheck["linkage"]>, { rocket: { spec } }: Board): Finding {
  const { zero_deg: zero, travel } = spec.stages.flatMap((stage) => stage.motors).find((mount) => mount.gimbal)!.gimbal!;
  const leans = AXES.flatMap((axis, i) => (zero[i] === 0 ? [] : [`${formatNumber(Math.abs(zero[i]!), 2)}° towards ${zero[i]! < 0 ? "−" : "+"}${axis}`]));
  const turns = AXES.flatMap((axis, i) => (travel[i] === 1 ? [] : [`${formatNumber(100 * Math.abs(travel[i]! - 1), 2)} % ${travel[i]! < 1 ? "less far" : "further"} in ${axis}`]));
  const off = [...(leans.length > 0 ? [`leans ${list(leans)} when it is told to stand in the middle`] : []), ...(turns.length > 0 ? [`turns ${list(turns)} than it is told to`] : [])];
  return {
    state: "look", code: code.trim(),
    text: `By the design, the thrust ${list(off)}. The board can make up for that, with this as line ${line} of ${file}. Once it does, set the linkage in the design back to a straight one, or it counts twice.`,
  };
}

const signed = (deg: number): string => `${deg < -0.05 ? "−" : deg > 0.05 ? "+" : ""}${formatFixed(Math.abs(deg), 1)}`;

function stability(loop: LoopAnalysis, { controller }: Board): Finding {
  const { tone, title, text } = stabilityOf(loop, controller.policy ? ({ type: "policy", checkpoint: controller.policy } satisfies ControllerSpec) : controller);
  // A network answers larger tilts less than proportionally, so what grows at first may stay small.
  const restless = controller.policy && loop.growth >= HARMLESS;
  return { state: tone === "ok" ? "fine" : "look", grave: tone === "danger", text: `${title}${restless ? ", as far as small tilts go: the nozzle will hardly rest. Whether it holds the rocket all the same is for the flights below to show." : `. ${text}`}` };
}

function launch({ launch: { time, weakest_thrust: weakest, problem } }: FirmwareCheck): Finding {
  if (problem || time === null || weakest === null) return { state: "look", grave: time === null, text: `${problem ?? "Nobody knows when"}.` };
  return { state: "fine", text: `${formatNumber(time, 2)} s after the ignition, and still with ${weakest <= LEAST_TRIED ? "half" : `${formatNumber(100 * weakest, 2)} % of`} the thrust.` };
}

/** Share of the thrust below which nobody has looked, as in ember_sim.deploy.firmware. */
const LEAST_TRIED = 0.5;

// --- in flight ---------------------------------------------------------------------------------------------

/** Judges the rehearsal, if there is one. */
function inRehearsal({ rehearsal, flying }: Pick<Evidence, "rehearsal" | "flying">, judge: (rehearsal: Rehearsal) => Finding, otherwise: string): Finding {
  if (rehearsal !== null) return known(rehearsal, judge);
  return flying.one ? { state: "working", text: "" } : { state: "open", text: otherwise };
}

/** Share of the time it steers for which the nozzle may be at its limits, and how often it may swing from one to the other. */
const AT_LIMIT = 0.05;
const SWINGS = 3;

function nozzle({ flown }: Rehearsal): Finding {
  const { nozzle: use, burnout } = factsOf(flown);
  const from = flown.flight.events.find((e) => e.name === "flight_computer" && e.detail === "BOOST")?.time;
  if (!use || burnout === null || from === undefined) return { state: "look", grave: true, text: "It does not steer in the rehearsal." };
  const steered = burnout - from;
  const limit = `${formatNumber(use.limit / RAD, 2)}°`;
  if (use.atLimit < 0.005) return { state: "fine", text: `Up to ${formatNumber(use.largest / RAD, 2)}° of the ${limit} there are, in the ${formatNumber(steered, 2)} s for which it steers.` };
  const text = `At its limit of ${limit} for ${formatNumber(use.atLimit, 2)} of the ${formatNumber(steered, 2)} s for which it steers.`;
  if (use.swings >= SWINGS) return { state: "look", text: `${text} It swings from one limit to the other ${use.swings} times.` };
  return { state: use.atLimit <= AT_LIMIT * steered ? "fine" : "look", text };
}

function release({ flown: { flight } }: Rehearsal): Finding {
  const top = findingsOf(flight).find((f) => f.event === "top")!;
  return { state: top.tone === "ok" ? "fine" : "look", grave: top.tone === "danger", text: `${top.lag ? `${sentence(top.lag.replace(/later$/, "after the top"))}. ` : ""}${top.remark || "The rehearsal does not get to the top."}` };
}

function spread({ batch, flying }: Evidence): Finding {
  if (flying.many) return { state: "working", text: "" };
  if (batch === null) return { state: "open", text: "Another motor, another wind and other sensor errors each time: many flights show how early or late it can come." };
  return known(batch, (summary) => {
    const { tone, title, text } = batchVerdict(summary);
    const range = summary.delay ? ` Released ${minus(formatFixed(summary.delay.min, 2))} to ${formatFixed(summary.delay.max, 2)} s after the top.` : "";
    return { state: tone === "ok" ? "fine" : "look", grave: tone === "danger", text: `${title}. ${text}${range}` };
  });
}
