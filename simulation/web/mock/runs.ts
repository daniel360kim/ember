import type { LogRow, MetricsRow, RunInfo, RunKind } from "../src/api/types";
import { random } from "./random";
import { analyze, VEHICLES } from "./vehicles";
import { simulateFlight } from "./flight";
import { flownMission } from "./fly";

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

let serial = 0;

export function addRun(kind: RunKind, name: string, config: Record<string, unknown>, fields: Partial<RunInfo> = {}, age = 0): MockRun {
  const created = Date.now() - age;
  const stamp = iso(created).replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
  const id = `${stamp}-${name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-${(0xa000 + ++serial).toString(16)}`;
  const run: MockRun = {
    info: {
      id, kind, name, status: "done", created: iso(created), started: iso(created + 1000), progress: 1, summary: {},
      git: { commit: "ade3cef0b7", branch: "main", dirty: false }, versions: { python: "3.12.8", torch: "2.6.0", platform: "Linux" }, ...fields,
    },
    config, metrics: [], log: [], snapshots: [], checkpoints: [], artifacts: {},
  };
  runs.set(id, run);
  return run;
}

export const say = (run: MockRun, text: string, level = "info", time = Date.now()): void => void run.log.push({ time: iso(time), level, text });

/** One row of a training curve that learns at a given pace. */
export function trainingRow(iteration: number, pace: number, noise: ReturnType<typeof random>): MetricsRow {
  const x = 1 - Math.exp(-iteration / pace);
  const row: MetricsRow = {
    iteration, wall_time: iteration * 1.31, env_steps: (iteration + 1) * 512 * 32,
    loss: 4.2 * (1 - x) + 0.32 + 0.12 * noise.normal() * (1 - 0.7 * x), reward: -3.4 + 3.1 * x + 0.1 * noise.normal(),
    grad_norm: 0.9 * (1 - 0.6 * x) * Math.exp(0.35 * noise.normal()), critic_loss: 0.8 * (1 - 0.8 * x) * Math.exp(0.3 * noise.normal()),
    learning_rate: 2e-3 * (1 - iteration / 400), steps_per_second: 41000 + 1500 * noise.normal(),
  };
  if (iteration % 10 === 0) {
    row.eval_success = Math.min(1, Math.max(0, 1.04 * x - 0.02 + 0.02 * noise.normal()));
    row.eval_tilt_rms_deg = 14 * (1 - x) + 1.1 + 0.15 * noise.normal();
    row.eval_cost = 3.8 * (1 - x) + 0.4 + 0.05 * noise.normal();
  }
  return row;
}

function finishedTraining(name: string, algorithm: string, pace: number, iterations: number, age: number, seed: number): void {
  const run = addRun("train", name, { name, vehicle: "atlas", algorithm: { type: algorithm }, policy: { type: "mlp", hidden: [64, 64] }, num_envs: 512, iterations, seed }, {}, age);
  const noise = random(seed);
  const start = Date.now() - age;
  say(run, `Training ${algorithm} on atlas with 512 environments`, "info", start);
  for (let i = 0; i < iterations; i++) {
    run.metrics.push(trainingRow(i, pace, noise));
    if (i % 10) continue;
    run.snapshots.push(i);
    say(run, `Iteration ${i}: success ${((run.metrics[i]!.eval_success as number) * 100).toFixed(0)} %, tilt ${(run.metrics[i]!.eval_tilt_rms_deg as number).toFixed(1)} deg`, "info", start + i * 1310);
  }
  const last = run.metrics.findLast((r) => r.eval_success !== undefined)!;
  run.info.ended = iso(start + iterations * 1310);
  run.info.summary = { success_rate: last.eval_success, tilt_rms_deg: last.eval_tilt_rms_deg, env_steps: iterations * 512 * 32, best_iteration: run.snapshots.at(-1) };
  run.checkpoints = ["best.pt", "last.pt"];
  run.artifacts = { "policy.json": JSON.stringify({ inputs: ["attitude_error", "body_rate"], hidden: [64, 64], outputs: 2 }, null, 1), "curves.csv": "iteration,loss\n0,4.5\n" };
}

function populate(): void {
  finishedTraining("shac baseline", "shac", 38, 200, 27 * HOUR, 11);
  finishedTraining("ppo 512 envs", "ppo", 95, 300, 25 * HOUR, 12);
  finishedTraining("bptt long horizon", "bptt", 24, 120, 5 * HOUR, 13);

  const flight = (name: string, vehicle: string, age: number, flights = 1) => {
    const { summary } = simulateFlight(analyze(VEHICLES[vehicle]!), 0);
    const run = addRun("flight", name, { ...flownMission({ name, vehicle, flights, launch: { mode: "rail", rail_length: 1.5 }, controller: { type: "pid", kp: 0.8, ki: 0.1, kd: 0.15 } }) }, { summary: { flights, ...summary }, ended: iso(Date.now() - age + (flights > 1 ? 41_000 : 1900)) }, age);
    say(run, `Flying ${vehicle}`, "info", Date.now() - age);
    say(run, `Apogee ${summary.apogee!.toFixed(1)} m at ${summary.apogee_time!.toFixed(2)} s`, "info", Date.now() - age + 1500);
    return run;
  };
  flight("nominal", "atlas", 3 * HOUR);
  flight("crosswind 200", "atlas", 2.6 * HOUR, 200).log.push({ time: iso(Date.now() - 2.6 * HOUR), level: "warning", text: "3 of 200 flights exceeded 20 deg of tilt" });

  const aero = addRun("aero", "panel sweep", { name: "panel sweep", vehicle: "pathfinder", solver: "panel", machs: [0.1, 0.3], alphas_deg: [0, 2, 4, 8] }, { summary: { conditions: 8, cn_alpha: 9.81, cp: 0.31 } }, 30 * HOUR);
  aero.info.ended = iso(Date.now() - 30 * HOUR + 14_000);
  for (let i = 0; i < 60; i++) aero.metrics.push({ iteration: i, wall_time: i * 0.2, residual: 10 ** (-i / 9), ca: 0.45 + 0.2 * Math.exp(-i / 8), cn: 0.36 * (1 - Math.exp(-i / 6)) });

  const failed = addRun("train", "sac wide net", { name: "sac wide net", vehicle: "atlas", algorithm: { type: "sac" } }, { status: "failed", error: "CUDA out of memory. Tried to allocate 1.17 GiB", progress: 0.08, ended: iso(Date.now() - 50 * HOUR + 60_000) }, 50 * HOUR);
  say(failed, "Training sac on atlas with 4096 environments", "info", Date.now() - 50 * HOUR);
  say(failed, "CUDA out of memory. Tried to allocate 1.17 GiB", "error", Date.now() - 50 * HOUR + 60_000);
  failed.artifacts = { "traceback.txt": 'Traceback (most recent call last):\n  File "jobs.py", line 58, in execute\nRuntimeError: CUDA out of memory. Tried to allocate 1.17 GiB\n' };

  const tune = addRun("tune", "pid gains", { name: "pid gains", vehicle: "atlas", method: "cma", iterations: 30 }, { summary: { cost: 0.412, kp: 1.12, ki: 0.21, kd: 0.244 }, ended: iso(Date.now() - 28 * HOUR + 95_000) }, 28 * HOUR);
  const noise = random(5);
  for (let i = 0; i < 30; i++) tune.metrics.push({ iteration: i, wall_time: i * 3.1, cost: 0.41 + 0.9 * Math.exp(-i / 6), kp: 1.12 - 0.3 * Math.exp(-i / 5), kd: 0.244 - 0.1 * Math.exp(-i / 5), sigma: 0.3 * Math.exp(-i / 9) * Math.exp(0.1 * noise.normal()) });
  tune.info.status = "stopped";

  addRun("train", "shac gusts", { name: "shac gusts", vehicle: "atlas", algorithm: { type: "shac" }, iterations: 400 }, { status: "running", progress: 0, started: iso(Date.now() - 120_000) }, 125_000);
}

populate();
