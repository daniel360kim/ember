import type { EvaluationSpec, TuneSpec, VehicleSpec } from "../src/api/specs";
import type { BurnFacts, ControllerSpec, ControllerSummary, GainSchedule, JsonSchema, LoopAnalysis, LoopSweep, MetricsRow, PhaseBudget, SavedController } from "../src/api/types";
import { complete, modelShape } from "../src/form/schema";
import type { Comparison, Contender, FlightOutcome, Measure, Pair } from "../src/pages/control/compare/comparison";
import schemas from "./fixtures/schemas.json";
import { random } from "./random";

/**
 * The control loop of a rocket that the air turns over: tilt'' = tipping * tilt - authority * nozzle, with the lag of the
 * servo, a delay, and the PID. Every other controller steers like a good PID here.
 */

const LAG = 0.06;
const DELAY = 0.012;
const TICK = 0.01;
const LIMIT_DB = 40;

const time = Array.from({ length: 33 }, (_, i) => 0.17 + 0.1 * i);
const thrust = time.map((t) => 14.4 + 11 * Math.exp(-(((t - 0.4) / 0.13) ** 2)));
const speed = time.map((t) => 9.6 * t);
export const burn: BurnFacts = { time, thrust, speed, altitude: time.map((t) => 4.8 * t * t), authority: thrust.map((f) => 5.2 * f), tipping: speed.map((v) => 0.03 * v * v) };
const average = burn.authority.reduce((a, b) => a + b, 0) / time.length;

type Gains = { kp: number; ki: number; kd: number };

/** The gains at an instant. */
function gainsAt(controller: ControllerSpec, i: number): Gains {
  const { kp, ki, kd } = "kp" in controller ? controller : { kp: 0.62, ki: 0.12, kd: 0.13 };
  const follows = controller.type !== "firmware" && !(controller.type === "pid" && controller.schedule === "none");
  const scale = follows ? average / burn.authority[i]! : 1;
  return { kp: kp * scale, ki: ki * scale, kd: kd * scale };
}

const db = (factor: number) => 20 * Math.log10(factor);
const deg = (angle: number) => (angle * 180) / Math.PI;
const grid = (from: number, to: number, n: number) => Array.from({ length: n }, (_, i) => from * (to / from) ** (i / (n - 1)));
const WIDE = grid(0.02, 300, 1500);

/** The open loop at one frequency: its gain, and how far its phase is from the one that would make it swing. */
function openLoop({ kp, ki, kd }: Gains, i: number, w: number): { gain: number; margin: number; controller: number } {
  const controller = Math.atan2(kd * w - ki / w, kp);
  const gain = (burn.authority[i]! * Math.hypot(kp, kd * w - ki / w)) / (Math.hypot(1, w * LAG) * (w * w + burn.tipping[i]!));
  return { gain, margin: controller - Math.atan(w * LAG) - w * (DELAY + TICK / 2), controller };
}

function instant(gains: Gains, i: number) {
  const loop = WIDE.map((w) => ({ w, ...openLoop(gains, i, w) }));
  const swings = loop.filter((p, k) => k > 0 && p.margin > 0 !== loop[k - 1]!.margin > 0).map((p) => p.gain);
  const high = swings.length > 0 ? swings.at(-1)! : loop.at(-1)!.gain;
  const low = swings.length > 1 ? swings[0]! : loop[0]!.gain;
  const [least, most] = [Math.max(1 / low, 10 ** (-LIMIT_DB / 20)), 1 / high];
  const crossing = loop.findLast((p, k) => k > 0 && p.gain < 1 && loop[k - 1]!.gain >= 1) ?? null;
  const disc = Math.min(...loop.map(({ gain, margin }) => {
    const [x, y] = [-gain * Math.cos(margin), -gain * Math.sin(margin)];
    return (2 * Math.hypot(1 + x, y)) / Math.hypot(1 - x, y);
  }));
  return { least, most, crossing, disc, stable: least < 1 && most > 1 };
}

function sweepOf(controller: ControllerSpec): LoopSweep {
  const all = time.map((_, i) => instant(gainsAt(controller, i), i));
  const margin = (f: (a: (typeof all)[number]) => number) => all.map((a) => (a.stable ? f(a) : null));
  return {
    time, steers: time.map((t) => controller.type !== "firmware" || t > 0.3), stable: all.map((a) => a.stable), gain_margin_db: margin((a) => db(a.most)), gain_reduction_db: margin((a) => -db(a.least)),
    phase_margin_deg: margin((a) => deg(a.crossing?.margin ?? 0)), crossover: margin((a) => a.crossing?.w ?? 0), delay_margin: margin((a) => (a.crossing ? a.crossing.margin / a.crossing.w : 0)), disc_margin: margin((a) => a.disc),
    growth_rate: time.map((_, i) => poles(gainsAt(controller, i), i)[0]![0]), least_gain: all.map((a) => a.least), most_gain: all.map((a) => a.most),
  };
}

/** Roots of a polynomial, the highest power first, by the method of Durand and Kerner. Those that die out last come first. */
function roots(coefficients: number[]): [number, number][] {
  const c = coefficients.map((x) => x / coefficients[0]!);
  const n = c.length - 1;
  const size = 1 + Math.max(...c.map(Math.abs)) ** (1 / n);
  let z = Array.from({ length: n }, (_, k): [number, number] => [size * Math.cos(0.4 + (2 * Math.PI * k) / n), size * Math.sin(0.4 + (2 * Math.PI * k) / n)]);
  for (let round = 0; round < 200; round++) {
    z = z.map(([x, y], k) => {
      let [p, q] = [1, 0];
      for (const a of c.slice(1)) [p, q] = [p * x - q * y + a, p * y + q * x];
      z.forEach(([u, v], other) => {
        if (other === k) return;
        const [r, s] = [x - u, y - v];
        const norm = r * r + s * s || 1e-12;
        [p, q] = [(p * r + q * s) / norm, (q * r - p * s) / norm];
      });
      return [x - p, y - q];
    });
  }
  return z.sort((a, b) => b[0] - a[0]);
}

/** Of the closed loop, or of the open one without gains. The delay is replaced by a fraction with the same phase at low frequencies. */
function poles({ kp, ki, kd }: Gains, i: number): [number, number][] {
  const h = (DELAY + TICK / 2) / 2;
  const [mu, a] = [burn.tipping[i]!, burn.authority[i]!];
  // s (1 + LAG s) (1 + h s) (s^2 - mu) + a (kd s^2 + kp s + ki) (1 - h s)
  const [two, one] = [LAG * h, LAG + h];
  return roots([two, one, 1 - mu * two - a * kd * h, -mu * one + a * (kd - kp * h), -mu + a * (kp - ki * h), a * ki].slice(0, ki > 0 ? 6 : 5));
}

function step({ kp, ki, kd }: Gains, i: number): Pick<LoopAnalysis, "step_time" | "step_tilt" | "step_nozzle"> {
  const clock = Array.from({ length: 201 }, (_, k) => k * TICK);
  let [tilt, rate, nozzle, sum, last] = [0, 0, 0, 0, 0];
  const rows = clock.map((): [number, number] => {
    const row: [number, number] = [tilt, nozzle];
    const command = kp * (tilt - 1) + ki * sum + kd * rate;
    for (let k = 0; k < 10; k++) {
      nozzle += ((k < 10 * (DELAY / TICK) ? last : command) - nozzle) * (TICK / 10 / LAG);
      rate += (burn.tipping[i]! * tilt - burn.authority[i]! * nozzle) * (TICK / 10);
      tilt += rate * (TICK / 10);
    }
    sum += (tilt - 1) * TICK;
    last = command;
    return row;
  });
  return { step_time: clock, step_tilt: rows.map(([x]) => [x, x]), step_nozzle: rows.map(([, y]) => [y, y]) };
}

export function analyzeLoop({ controller, time: wanted }: { controller: ControllerSpec; time?: number }): LoopAnalysis {
  const sweep = sweepOf(controller);
  const badness = time.map((_, i) => (!sweep.steers[i] ? -Infinity : sweep.stable[i] ? -sweep.disc_margin[i]! : 10 + sweep.growth_rate[i]!));
  const worst = badness.indexOf(Math.max(...badness));
  const i = wanted === undefined ? worst : time.reduce((best, t, k) => (Math.abs(t - wanted) < Math.abs(time[best]! - wanted) ? k : best), 0);
  const gains = gainsAt(controller, i);
  const frequency = grid(0.1, Math.PI / TICK, 300);
  const loop = frequency.map((w) => openLoop(gains, i, w));
  const { crossing } = instant(gains, i);
  const phase: PhaseBudget | null = crossing && {
    frequency: crossing.w, margin: deg(crossing.margin), controller: deg(crossing.controller), servo: -deg(Math.atan(crossing.w * LAG)), delay: -deg(crossing.w * DELAY), sampling: -deg((crossing.w * TICK) / 2), airframe: 0,
  };
  return {
    time: time[i]!, worst: time[worst]!, stable: sweep.stable[i]!, growth: Math.exp(sweep.growth_rate.reduce<number>((sum, r) => sum + Math.max(0, r!) * 0.1, 0)), sweep, burn, frequency,
    gain_db: loop.map(({ gain }) => [db(gain), db(gain)]), phase_deg: loop.map(({ margin }) => [deg(margin) - 180, deg(margin) - 180]),
    open_loop_poles: poles({ kp: 0, ki: 0, kd: 0 }, i), closed_loop_poles: poles(gains, i), ...step(gains, i), phase,
  };
}

export function scheduleOf({ controller }: { controller: ControllerSpec }): GainSchedule {
  if (controller.type !== "pid" && controller.type !== "lqr") return { time: [], gains: {} };
  const gains = time.map((_, i) => gainsAt(controller, i));
  return { time, gains: { kp: gains.map((g) => g.kp), ki: gains.map((g) => g.ki), kd: gains.map((g) => g.kd) } };
}

// --- saved controllers ------------------------------------------------------------------------------------------

const saved = new Map<string, { spec: SavedController; modified: string }>();

export function keepController(id: string, spec: object): { id: string; spec: SavedController } {
  const whole = complete(modelShape(schemas.mission as unknown as JsonSchema, "MissionSpec"), { ...spec, name: "" }) as SavedController;
  const { name, vehicle } = spec as SavedController;
  const kept = { name, vehicle: typeof vehicle === "string" ? vehicle : null, controller: whole.controller, estimator: whole.estimator };
  saved.set(id, { spec: kept, modified: new Date().toISOString() });
  return { id, spec: kept };
}

keepController("atlas-soft", { name: "Atlas soft", vehicle: "atlas", controller: { type: "pid", kp: 0.5, ki: 0.1, kd: 0.1 }, estimator: { type: "mahony" } });

export const listControllers = (): ControllerSummary[] => [...saved].map(([id, { spec, modified }]) => ({ id, name: spec.name, description: "", modified, vehicle: spec.vehicle as string | null, controller: spec.controller, estimator: spec.estimator ?? null }));
export const findController = (id: string): { id: string; spec: SavedController } | null => (saved.has(id) ? { id, spec: saved.get(id)!.spec } : null);
export const dropController = (id: string): boolean => saved.delete(id);

// --- comparisons and searches --------------------------------------------------------------------------------------

const MEASURES: Record<string, Measure> = {
  tilt_rms_deg: { label: "RMS tilt", unit: "deg", better: -1 }, tilt_max_deg: { label: "Largest tilt", unit: "deg", better: -1 }, tilt_end_deg: { label: "Tilt at burnout", unit: "deg", better: -1 },
  gimbal_rms_deg: { label: "Nozzle angle", unit: "deg", better: -1 }, gimbal_speed_deg_s: { label: "Nozzle speed", unit: "deg/s", better: -1 }, apogee: { label: "Apogee", unit: "m", better: 1 },
};

const percentile = (values: number[], p: number) => values.toSorted((a, b) => a - b)[Math.round((p / 100) * (values.length - 1))]!;
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);

/** The rarer a controller's margin, the more it tilts and the more flights it loses. */
export function comparisonOf(contenders: { name: string; controller: ControllerSpec }[], flights: number): Comparison {
  const luck = random(7);
  const parameters = Array.from({ length: flights }, () => ({ servo_lag_scale: 0.7 + 0.7 * luck.uniform(), thrust_scale: 0.95 + 0.1 * luck.uniform() }));
  const flown = contenders.map(({ name, controller }) => {
    const margin = Math.min(...sweepOf(controller).disc_margin.map((d) => d ?? 0));
    const own = random(name.length + 1);
    const slack = parameters.map((p) => margin + 0.32 - 0.3 * p.servo_lag_scale + 0.05 * own.normal());
    const tilt = slack.map((s) => 1.2 + 0.4 / Math.max(0.06, s + 0.1));
    const lost = slack.map((s) => s < -0.09);
    const numbers: Record<string, number[]> = {
      tilt_rms_deg: tilt, tilt_max_deg: tilt.map((t) => 1.9 * t), tilt_end_deg: tilt.map((t) => 0.8 * t), gimbal_rms_deg: tilt.map((t) => 0.7 * t), gimbal_speed_deg_s: tilt.map((t) => 9 * t), apogee: tilt.map((t) => 98 - 1.4 * t),
    };
    return { name, controller, lost, numbers };
  });
  return {
    flights, measures: MEASURES, parameters, contenders: flown.map(contenderOf), pairs: flown.flatMap((a, i) => flown.slice(i + 1).map((b) => pairOf(a, b))),
    results: Object.fromEntries(flown.map((c) => [c.name, { outcome: c.lost.map((l): FlightOutcome => (l ? "lost" : "held")), lost_at: c.lost.map((l) => (l ? 2.4 : null)), ...c.numbers } as unknown as Comparison["results"][string]])),
  };
}

interface Flown {
  name: string;
  controller: ControllerSpec;
  lost: boolean[];
  numbers: Record<string, number[]>;
}

function contenderOf({ name, controller, lost, numbers }: Flown): Contender {
  const n = lost.length;
  const count = lost.filter((l) => !l).length;
  const clock = Array.from({ length: 80 }, (_, i) => i * 0.04);
  const at = (p: number) => clock.map((t) => 2 * Math.exp(-3 * t) + percentile(numbers.tilt_rms_deg!, p) * (0.6 + 0.15 * t * (p / 50)));
  return {
    name, controller, estimator: "mahony", held: { count, rate: count / n, interval: [Math.max(0, count / n - 2.6 / n - 0.01), Math.min(1, count / n + 0.8 / n)] }, outcomes: { held: count, ...(count < n && { lost: n - count }) },
    numbers: Object.fromEntries(Object.entries(numbers).map(([id, v]) => [id, { mean: mean(v), p5: percentile(v, 5), p25: percentile(v, 25), p50: percentile(v, 50), p75: percentile(v, 75), p95: percentile(v, 95), max: Math.max(...v) }])),
    tilt: { time: clock, p5: at(5), p25: at(25), p50: at(50), p75: at(75), p95: at(95) }, influences: { tilt_rms_deg: [{ parameter: "servo_lag_scale", component: null, correlation: 0.71 }] },
    causes: count < n ? { examined: lost.flatMap((l, i) => (l ? [i] : [])).slice(0, 10), saved_by: [{ parameter: "servo_lag_scale", share: 1 }] } : null,
  };
}

function pairOf(a: Flown, b: Flown): Pair {
  const count = (f: (x: boolean, y: boolean) => boolean) => a.lost.filter((l, i) => f(!l, !b.lost[i]!)).length;
  const [first, second] = [count((x, y) => x && !y), count((x, y) => !x && y)];
  const shared = a.lost.flatMap((l, i) => (!l && !b.lost[i] ? [i] : []));
  const differences = Object.entries(MEASURES).map(([id, { better }]) => {
    const d = shared.map((i) => a.numbers[id]![i]! - b.numbers[id]![i]!);
    const middle = mean(d);
    const half = 2 * Math.sqrt(mean(d.map((x) => (x - middle) ** 2)) / Math.max(1, d.length));
    return [id, { mean: middle, interval: [middle - half, middle + half] as [number, number], first_better: d.filter((x) => x * better > 0).length / Math.max(1, d.length) }];
  });
  return { first: a.name, second: b.name, both: shared.length, only_first: first, only_second: second, neither: count((x, y) => !x && !y), p_value: Math.min(1, 2 * 0.5 ** Math.abs(first - second)), differences: Object.fromEntries(differences) };
}

export const evaluationOf = (config: object): Comparison => comparisonOf((config as EvaluationSpec).contenders, (config as EvaluationSpec).flights ?? 200);

/** Settings of a job with everything they leave out. */
export const completeJob = <T extends object>(model: "TuneSpec" | "EvaluationSpec", vehicle: VehicleSpec, spec: object): T =>
  ({ ...(complete(modelShape((model === "TuneSpec" ? schemas.tune : schemas.evaluate) as unknown as JsonSchema, model), { ...spec, vehicle: "" }) as T), vehicle });

/** What a search finds: gains with the same proportions as before, moved to where they have the most room. `row`: the metrics of a round. */
export function searchOf(config: object): { summary: Record<string, unknown>; comparison: Comparison; row: (i: number, total: number) => MetricsRow } {
  const { controller, bounds } = config as TuneSpec & { vehicle: VehicleSpec };
  const { least_gain: least, most_gain: most } = sweepOf(controller);
  const factor = Math.sqrt(Math.max(...least.map((v) => v ?? 1)) * Math.min(...most.map((v) => v ?? 1)));
  const before = controller as unknown as Record<string, number>;
  const names = Object.keys(bounds ?? {}).length > 0 ? Object.keys(bounds) : ["kp", "ki", "kd"].filter((name) => name in controller);
  const found = { ...controller, ...Object.fromEntries(names.map((name) => [name, Number((before[name]! * factor).toPrecision(4))])) } as ControllerSpec;
  const after = found as unknown as Record<string, number>;
  const comparison = comparisonOf([{ name: "before", controller }, { name: "after", controller: found }], 200);
  const contenders = Object.fromEntries(comparison.contenders.map((c) => [c.name, { success_rate: c.held.rate, at_least: c.held.interval[0], ...Object.fromEntries(Object.entries(c.numbers).map(([id, v]) => [id, v.p50])), tilt_rms_p95_deg: c.numbers.tilt_rms_deg!.p95 }]));
  const smallest = (c: ControllerSpec) => {
    const sweep = sweepOf(c);
    const min = (values: (number | null)[]) => Math.min(...values.filter((v) => v !== null));
    return { stable_share: mean(sweep.stable.map(Number)), gain_margin_db: min(sweep.gain_margin_db), gain_reduction_db: min(sweep.gain_reduction_db), phase_margin_deg: min(sweep.phase_margin_deg), delay_margin: min(sweep.delay_margin), disc_margin: min(sweep.disc_margin) };
  };
  return {
    summary: {
      controller: found, gains: Object.fromEntries(names.map((name) => [name, { before: before[name], after: after[name], low: bounds?.[name]?.[0] ?? before[name]! / 8, high: bounds?.[name]?.[1] ?? before[name]! * 8 }])),
      objective: { before: 2.1, after: 0.6 }, contenders, margins: { before: smallest(controller), after: smallest(found) },
    },
    comparison,
    row: (i, total) => {
      const noise = random(i + 1);
      return {
        iteration: i, wall_time: 3 * i, objective: (0.5 + 2 * Math.exp((-4 * i) / total)) * Math.exp(0.3 * noise.normal()), success_rate: Math.min(1, 1 - 0.2 * Math.exp((-5 * i) / total) * noise.uniform()),
        sigma: 0.15 * Math.exp((-2 * i) / total), ...Object.fromEntries(names.map((name) => [name, before[name]! * factor ** Math.min(1, (1.3 * (i + 1)) / total)])),
      };
    },
  };
}
