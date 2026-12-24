import type { EvaluationSpec, TuneSpec } from "../src/api/specs";
import type { LogRow, MetricsRow, RunInfo, RunKind } from "../src/api/types";
import { completeJob, evaluationOf, searchOf } from "./control";
import { VEHICLES } from "./vehicles";
import { flightsOf, flightSummary, flownMission } from "./fly";
import { summaryOf, trainedOn, trainingRow } from "./training";

/** Runs in memory: a finished one of every interesting sort, and a training run in progress. */

export interface MockRun {
  info: RunInfo;
  config: Record<string, unknown>;
  metrics: MetricsRow[];
  log: LogRow[];
  snapshots: number[];
  checkpoints: string[];
  artifacts: Record<string, string>;
}

export const runs = new Map<string, MockRun>();

const HOUR = 3600_000;
const iso = (time: number) => new Date(time).toISOString().replace(/\.\d+Z$/, "+00:00");

/** Of the vehicle in a configuration, which is there in full or by its id. */
const vehicleName = ({ vehicle }: Record<string, unknown>): string | null => (typeof vehicle === "string" ? (VEHICLES[vehicle]?.name ?? vehicle) : ((vehicle as { name: string } | undefined)?.name ?? null));

let serial = 0;

export function addRun(kind: RunKind, name: string, config: Record<string, unknown>, fields: Partial<RunInfo> = {}, age = 0): MockRun {
  const created = Date.now() - age;
  const stamp = iso(created).replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
  const id = `${stamp}-${name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-${(0xa000 + ++serial).toString(16)}`;
  const run: MockRun = {
    info: {
      id, kind, name, vehicle: vehicleName(config), status: "done", created: iso(created), started: iso(created + 1000), progress: 1, summary: {},
      git: { commit: "ade3cef0b7", branch: "main", dirty: false }, versions: { python: "3.12.8", torch: "2.6.0", platform: "Linux" }, ...fields,
    },
    config, metrics: [], log: [], snapshots: [], checkpoints: [], artifacts: {},
  };
  runs.set(id, run);
  return run;
}

export const say = (run: MockRun, text: string, level = "info", time = Date.now()): void => void run.log.push({ time: iso(time), level, text });

function finishedTraining(name: string, algorithm: object, iterations: number, age: number): void {
  const spec = trainedOn({ name, vehicle: "atlas", algorithm, policy: { observations: ["attitude_error", "body_rate", "previous_action"] }, num_envs: 256, iterations });
  const run = addRun("train", name, { ...spec }, {}, age);
  for (let i = 0; i <= iterations; i++) {
    run.metrics.push(trainingRow(i, spec));
    if (i % spec.eval_every === 0) run.snapshots.push(i);
  }
  run.info.ended = iso(Date.now() - age + iterations * 1300);
  run.info.summary = summaryOf(run.metrics);
  run.checkpoints = ["best.pt", "last.pt"];
}

function populate(): void {
  finishedTraining("shac baseline", { type: "shac" }, 200, 27 * HOUR);
  finishedTraining("ppo 256 rockets", { type: "ppo" }, 300, 25 * HOUR);
  finishedTraining("bptt short window", { type: "bptt", horizon: 32, learning_rate: 0.01 }, 120, 5 * HOUR);

  const flight = (name: string, vehicle: string, age: number, flights = 1) => {
    const run = addRun("flight", name, { ...flownMission({ name, vehicle, flights, launch: { mode: "rail", rail_length: 1.5 }, controller: { type: "pid", kp: 0.8, ki: 0.1, kd: 0.15 } }) }, { ended: iso(Date.now() - age + (flights > 1 ? 41_000 : 1900)) }, age);
    const flown = flightsOf(run.info.id, VEHICLES[vehicle]!, flights);
    run.info.summary = flightSummary(flown);
    say(run, `Flying ${vehicle}`, "info", Date.now() - age);
    say(run, `Apogee ${flown[0]!.summary.apogee!.toFixed(1)} m at ${flown[0]!.summary.apogee_time!.toFixed(2)} s`, "info", Date.now() - age + 1500);
    return run;
  };
  flight("nominal", "atlas", 3 * HOUR);
  flight("crosswind 200", "atlas", 2.6 * HOUR, 200).log.push({ time: iso(Date.now() - 2.6 * HOUR), level: "warning", text: "3 of 200 flights exceeded 20 deg of tilt" });

  const aero = addRun("aero", "panel sweep", { name: "panel sweep", vehicle: "pathfinder", solver: "panel", machs: [0.1, 0.3], alphas_deg: [0, 2, 4, 8] }, { summary: { conditions: 8, cn_alpha: 9.81, cp: 0.31 } }, 30 * HOUR);
  aero.info.ended = iso(Date.now() - 30 * HOUR + 14_000);
  for (let i = 0; i < 60; i++) aero.metrics.push({ iteration: i, wall_time: i * 0.2, residual: 10 ** (-i / 9), ca: 0.45 + 0.2 * Math.exp(-i / 8), cn: 0.36 * (1 - Math.exp(-i / 6)) });

  const failed = addRun("train", "sac wide net", { ...trainedOn({ name: "sac wide net", vehicle: "atlas", algorithm: { type: "sac" }, num_envs: 4096 }) }, { status: "failed", error: "CUDA out of memory. Tried to allocate 1.17 GiB", progress: 0.08, ended: iso(Date.now() - 50 * HOUR + 60_000) }, 50 * HOUR);
  say(failed, "Training sac on atlas with 4096 environments", "info", Date.now() - 50 * HOUR);
  say(failed, "CUDA out of memory. Tried to allocate 1.17 GiB", "error", Date.now() - 50 * HOUR + 60_000);
  failed.artifacts = { "traceback.txt": 'Traceback (most recent call last):\n  File "jobs.py", line 58, in execute\nRuntimeError: CUDA out of memory. Tried to allocate 1.17 GiB\n' };

  const pid = { type: "pid", kp: 0.8, ki: 0.1, kd: 0.15 };
  const breeze = { wind: { model: "power_law", speed: 2.5 }, turbulence: { model: "dryden", intensity: 0.15 } };
  const tuning = completeJob<TuneSpec>("TuneSpec", VEHICLES.atlas!, { name: "pid gains", environment: breeze, controller: pid, estimator: { type: "mahony" }, iterations: 30 });
  const { summary, comparison, row } = searchOf(tuning);
  const tune = addRun("tune", tuning.name, { ...tuning }, { summary, ended: iso(Date.now() - 28 * HOUR + 95_000) }, 28 * HOUR);
  for (let i = 0; i < 30; i++) tune.metrics.push(row(i, 30));
  tune.artifacts = { "comparison.json": JSON.stringify(comparison) };

  const contest = completeJob<EvaluationSpec>("EvaluationSpec", VEHICLES.atlas!, { name: "PID against LQR and INDI", environment: breeze, estimator: { type: "mahony" }, contenders: [{ name: "PID", controller: pid }, { name: "LQR", controller: { type: "lqr" } }, { name: "INDI", controller: { type: "indi" } }] });
  const result = evaluationOf(contest);
  const evaluate = addRun("evaluate", contest.name, { ...contest }, { summary: { flights: result.flights, best: "LQR", contenders: Object.fromEntries(result.contenders.map((c) => [c.name, { success_rate: c.held.rate }])) }, ended: iso(Date.now() - 26 * HOUR + 140_000) }, 26 * HOUR);
  evaluate.artifacts = { "comparison.json": JSON.stringify(result) };

  addRun("train", "shac gusts", { ...trainedOn({ name: "shac gusts", vehicle: "atlas", algorithm: { type: "shac" }, iterations: 400 }) }, { status: "running", progress: 0, started: iso(Date.now() - 120_000) }, 125_000);
}

populate();
