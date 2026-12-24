import type { FlightEvent } from "../../../api/types";
import { formatNumber } from "../../../lib/format";
import type { Flight } from "../../../state/flights";
import type { Tone } from "../../../ui";
import { GENTLE } from "../../fly/replay/facts";

/** What the flight computer took a flight for, next to what it was. */

/** Parts of a flight, for the rocket and for what its flight computer believes. */
export type Phase = "pad" | "burn" | "coast" | "fall" | "canopy" | "ground" | "error";

export interface Stretch {
  phase: Phase;
  name: string;
  /** For where there is little room. */
  short: string;
  from: number;
  to: number;
}

/** States of the firmware (ember_sim.deploy.firmware.STATES) that last, and the part of the flight each stands for. */
const STATES: Record<string, Phase> = { ARMED: "pad", BOOST: "burn", COAST: "coast", DESCENT: "fall", LANDED: "ground", ERROR: "error" };

const first = (flight: Flight, name: string): FlightEvent | undefined => flight.events.find((e) => e.name === name);

/** s after the last event that are still shown. */
const AFTER = 1;

/** The recording ends with the touchdown, while the flight computer may be watched for longer. */
export const endOf = (flight: Flight): number => Math.max(flight.duration, ...flight.events.filter((e) => e.time > flight.duration).map((e) => e.time + AFTER));

/** The last burnout on the way up. */
function burnoutOf(flight: Flight): FlightEvent | undefined {
  const top = first(flight, "apogee")?.time ?? Infinity;
  return flight.events.findLast((e) => e.name === "burnout" && e.time <= top);
}

/** Leaves out what never began, and lets every part end where the next one begins. */
function joined(marks: readonly (Omit<Stretch, "from" | "to"> & { from: number | undefined })[], end: number): Stretch[] {
  const begun = marks.filter((m): m is Omit<Stretch, "to"> => m.from !== undefined).sort((a, b) => a.from - b.from);
  return begun.map((mark, i) => ({ ...mark, to: begun[i + 1]?.from ?? end })).filter((s) => s.to > s.from);
}

/** What the rocket did. */
export function flownStretches(flight: Flight): Stretch[] {
  const [apogee, opened] = [first(flight, "apogee")?.time, first(flight, "deploy")?.time];
  return joined(
    [
      { phase: "pad", name: "On the pad", short: "Pad", from: 0 }, { phase: "burn", name: "Motor burns", short: "Burns", from: first(flight, "liftoff")?.time },
      { phase: "coast", name: "Coasts", short: "Coasts", from: burnoutOf(flight)?.time },
      // Under an open canopy nothing else is worth saying.
      { phase: "fall", name: "Falls", short: "Falls", from: opened !== undefined && apogee !== undefined && opened <= apogee ? undefined : apogee },
      { phase: "canopy", name: "Under the canopy", short: "Canopy", from: opened }, { phase: "ground", name: "On the ground", short: "Ground", from: first(flight, "landing")?.time },
    ],
    endOf(flight),
  );
}

const statesOf = (flight: Flight): FlightEvent[] => flight.events.filter((e) => e.name === "flight_computer");

/** What the flight computer took it for. */
export const believedStretches = (flight: Flight): Stretch[] =>
  joined(statesOf(flight).flatMap(({ detail: name, time: from }) => (STATES[name] ? [{ phase: STATES[name], name, short: name, from }] : [])), endOf(flight));

// --- one against the other -------------------------------------------------------------------------------

/** Something that happened, and when the flight computer noticed. */
export interface Finding {
  event: "launch" | "burnout" | "top" | "landing";
  /** The state it enters then. */
  state: string;
  /** s; null for what did not come to pass. */
  happened: number | null;
  noticed: number | null;
  tone: Tone;
  /** "0.14 s later", "1.2 s too early". Empty without both. */
  lag: string;
  /** What to make of it. */
  remark: string;
}

/** s by which it may be ahead of an event and still be right, as in ember_sim.deploy.rehearsal. */
const AHEAD = 0.25;
/** s without steering, off the guide, that a rocket survives; the same there. */
const UNSTEERED = 0.3;
/** s after the top that are still near it. */
const NEAR = 1;
/** s between two states that follow each other without a reason in between: some turns of its loop. */
const AT_ONCE = 0.02;

const seconds = (time: number): string => `${formatNumber(Math.abs(time), 2)} s`;
const lagText = (lag: number): string => (Math.abs(lag) < 0.005 ? "at once" : `${seconds(lag)} ${lag < 0 ? "too early" : "later"}`);

export function findingsOf(flight: Flight): Finding[] {
  const entered = Object.fromEntries(statesOf(flight).map((e) => [e.detail, e]));
  const found = (event: Finding["event"], state: string, happened: number | undefined, judge: (lag: number) => Pick<Finding, "tone" | "remark">, missing: Pick<Finding, "tone" | "remark">): Finding => {
    const noticed = entered[state]?.time;
    const both = happened !== undefined && noticed !== undefined;
    return { event, state, happened: happened ?? null, noticed: noticed ?? null, lag: both ? lagText(noticed - happened) : "", ...(both ? judge(noticed - happened) : missing) };
  };
  const [liftoff, exit, apogee, landing, release] = ["liftoff", "rail_exit", "apogee", "landing", "release"].map((name) => first(flight, name));
  const flying = liftoff !== undefined;
  return [
    found(
      "launch", "BOOST", liftoff?.time,
      (lag) => {
        const free = liftoff!.time + lag - (exit ?? liftoff)!.time;
        if (lag < -AHEAD) return { tone: "danger", remark: "Before it has moved. The nozzle swings on the pad." };
        if (free <= 0) return { tone: "ok", remark: `It steers from here on, ${seconds(free)} before it leaves the rail or rod.` };
        if (free <= UNSTEERED) return { tone: "ok", remark: exit ? `It steers from here on, ${seconds(free)} after it has left the rail or rod.` : "It steers from here on." };
        return { tone: "warn", remark: `Until here nothing steers it, ${seconds(free)} of that in free flight.` };
      },
      flying ? { tone: "danger", remark: "Never noticed: the nozzle stays centred and the parachute stowed." } : { tone: "neutral", remark: "It did not lift off." },
    ),
    found("burnout", "COAST", burnoutOf(flight)?.time, (lag) => (lag < -AHEAD ? { tone: "warn", remark: "The motor still burns. From here on it looks for the top." } : { tone: "ok", remark: "It looks for the top from here on." }), { tone: "neutral", remark: "" }),
    found(
      "top", "APOGEE", apogee?.time,
      (lag) => {
        const speed = release && `at ${formatNumber(release.speed, 2)} m/s`;
        if (!release) return { tone: "danger", remark: "The parachute stays stowed." };
        const hasty = lag < -AHEAD && entered.APOGEE!.time - (entered.COAST?.time ?? 0) < AT_ONCE;
        if (release.speed > GENTLE) return { tone: "danger", remark: `${hasty ? "It believes to be past the top as soon as the motor is out, and" : "It"} releases the parachute ${speed}. A thin canopy may tear from ${GENTLE} m/s on.` };
        return { tone: lag > NEAR ? "warn" : "ok", remark: `It centres the nozzle and releases the parachute, ${speed}.` };
      },
      flying && landing ? { tone: "danger", remark: "Never noticed: the parachute stays stowed." } : { tone: "neutral", remark: "" },
    ),
    found("landing", "LANDED", landing?.time, (lag) => (lag < 0 ? { tone: "warn", remark: "It still hangs under its canopy." } : { tone: "ok", remark: "It waits until everything has been still for some seconds." }), { tone: "neutral", remark: !landing ? "" : endOf(flight) - landing.time < NEAR ? "The recording ends with the touchdown." : "Not noticed until the end of the recording." }),
  ];
}

const TITLES: Record<Finding["event"], { never: string; wrong: string }> = {
  launch: { never: "The launch goes unnoticed", wrong: "The launch is not noticed in time" }, burnout: { never: "The burnout goes unnoticed", wrong: "It takes the motor for burnt out too early" },
  top: { never: "The parachute stays stowed", wrong: "The parachute comes at the wrong time" }, landing: { never: "The landing goes unnoticed", wrong: "It takes something else for the landing" },
};

/** What the flight comes to for its flight computer: the worst that has happened, or that nothing has. */
export function verdictOf(flight: Flight, findings: readonly Finding[]): { tone: Tone; title: string; text: string } {
  const worst = findings.find((f) => f.tone === "danger") ?? findings.find((f) => f.tone === "warn");
  const said = worst && [worst.lag && `${worst.lag}.`, worst.remark].filter(Boolean).join(" ");
  const fallen = first(flight, "lost_control");
  if (fallen) return { tone: "danger", title: "The rocket falls over while the motor burns", text: `Its nose is below the horizon ${formatNumber(fallen.time, 2)} s after the ignition.${worst?.event === "launch" ? ` The launch is noticed ${said}` : ""}` };
  if (worst) return { tone: worst.tone, title: TITLES[worst.event][worst.noticed === null ? "never" : "wrong"], text: said! };
  if (findings[0]!.happened === null) return { tone: "neutral", title: "The rocket does not lift off", text: "So there is nothing to notice." };
  const lags = findings.slice(0, 3).filter((f) => f.lag).map((f) => f.lag.replace(/ later$/, ""));
  return { tone: "ok", title: "Every state comes in its time", text: `Launch, burnout and top are noticed ${lags.slice(0, -1).join(", ")} and ${lags.at(-1)} later.` };
}
