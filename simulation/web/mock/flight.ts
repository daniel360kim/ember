import type { EmberArray } from "../src/api/emb1";
import type { Analysis, FlightEvent } from "../src/api/types";
import channels from "./fixtures/channels.json";
import { random } from "./random";
import { MOTOR } from "./vehicles";

/** A plausible flight of a small thrust-vectored rocket: point mass plus a damped attitude loop. */

const G = 9.80665;
const DT = 0.02;

const thrustAt = (t: number, scale: number): number => {
  const x = t / MOTOR.burn_time;
  if (x <= 0 || x >= 1) return 0;
  const peak = 11 * Math.exp(-(((x - 0.12) / 0.06) ** 2));
  return scale * MOTOR.average_thrust * (Math.min(1, x / 0.05) * 0.96 * Math.min(1, (1 - x) / 0.04)) + peak * scale;
};

type Vec = [number, number, number];

/** Attitude that tilts the nose by (east, north) radians from vertical. */
function tiltQuaternion(east: number, north: number): [number, number, number, number] {
  const angle = Math.hypot(east, north);
  const s = angle > 1e-9 ? Math.sin(angle / 2) / angle : 0.5;
  return [-north * s, east * s, 0, Math.cos(angle / 2)];
}

export interface MockFlight {
  time: Float64Array<ArrayBuffer>;
  data: Record<string, [EmberArray, number[]]>;
  events: FlightEvent[];
  summary: Record<string, number>;
  parameters: Record<string, number | number[]>;
}

/** Flight 0 is nominal, any other one is dispersed. `breeze`: the nominal wind, m/s east and north. */
export function simulateFlight(vehicle: Analysis, seed: number, stopAtBurnout = false, breeze: readonly [number, number] = [2.4, 0.8]): MockFlight {
  const noise = random(seed + 1);
  const scale = seed === 0 ? 1 : 1 + 0.03 * noise.normal();
  const wind: Vec = seed === 0 ? [...breeze, 0] : [breeze[0] + 1.5 * noise.normal(), breeze[1] + 1.5 * noise.normal(), 0];
  const disturbance = 0.04 * noise.normal();
  const delay = seed === 0 ? 0.2 : Math.max(0.02, 0.4 + 0.25 * noise.normal());
  const rows: Record<string, number[]> = Object.fromEntries(Object.keys(channels).map((name) => [name, []]));
  const time: number[] = [];
  const events: FlightEvent[] = [{ name: "ignition", time: 0, altitude: 0, speed: 0, detail: "" }];
  const position: Vec = [0, 0, 0];
  const velocity: Vec = [0, 0, 0];
  let tilt = [0.035, -0.02];
  let rate = [0, 0];
  let gimbal = [0, 0];
  let maxSpeed = 0;
  let maxAcceleration = 0;
  let railSpeed = 0;
  let chute = false;
  const happened = new Set(["ignition"]);
  const event = (name: string, t: number, detail = "") => {
    if (happened.has(name)) return;
    happened.add(name);
    events.push({ name, time: t, altitude: position[2], speed: Math.hypot(...velocity), detail });
  };

  for (let t = 0; t < 240; t += DT) {
    const thrust = thrustAt(t, scale);
    const burnt = Math.min(1, t / MOTOR.burn_time);
    const mass = vehicle.mass.total - vehicle.mass.propellant * burnt;
    const cg = vehicle.cg.loaded + (vehicle.cg.empty - vehicle.cg.loaded) * burnt;
    const rho = 1.225 * Math.exp(-position[2] / 8500);
    const air: Vec = [velocity[0] - wind[0], velocity[1] - wind[1], velocity[2]];
    const airspeed = Math.hypot(...air);
    const q = 0.5 * rho * airspeed ** 2;
    const cdArea = chute ? 0.8 * 0.64 : 0.42 * vehicle.ref_area;
    const drag = q * cdArea;
    const powered = thrust > 0;
    const target = powered ? [0, 0] : [Math.atan2(air[0], Math.max(4, Math.abs(air[2]))) * 0.4, Math.atan2(air[1], Math.max(4, Math.abs(air[2]))) * 0.4];
    const command = powered ? [0, 1].map((i) => Math.max(-0.087, Math.min(0.087, 0.8 * (tilt[i]! - target[i]!) + 0.17 * rate[i]!))) : [0, 0];
    gimbal = gimbal.map((g, i) => g + (command[i]! - g) * (DT / 0.04));
    const gust = 0.35 * Math.sin(1.7 * t + seed) + 0.25 * Math.sin(5.1 * t) + 0.2 * noise.normal();
    rate = rate.map((w, i) => {
      const inertia = vehicle.inertia.loaded[0]!;
      const moment = (powered ? -thrust * cg * Math.sin(gimbal[i]!) : (target[i]! - tilt[i]!) * 1.6 * inertia - 1.2 * w * inertia) + (disturbance * (1 - i) + 0.05 * gust) * (powered ? 1 : 0.2);
      return w + (moment / inertia) * DT;
    });
    tilt = tilt.map((a, i) => a + rate[i]! * DT);
    const direction: Vec = [Math.sin(tilt[0]!), Math.sin(tilt[1]!), Math.sqrt(Math.max(0, 1 - Math.sin(tilt[0]!) ** 2 - Math.sin(tilt[1]!) ** 2))];
    const onPad = position[2] <= 0 && thrust < mass * G;
    const acceleration = [0, 1, 2].map((i) => (thrust * direction[i]! - (airspeed > 0 ? (drag * air[i]!) / airspeed : 0)) / mass - (i === 2 ? G : 0)) as Vec;
    if (onPad && velocity[2] <= 0) acceleration.fill(0);

    const altitude = position[2];
    const speed = Math.hypot(...velocity);
    const force = Math.hypot(acceleration[0], acceleration[1], acceleration[2] + G);
    const alpha = airspeed > 2 ? Math.min(0.6, Math.abs(tilt[0]! - air[0] / Math.max(airspeed, 5)) + 0.004) : 0;
    const angle = Math.hypot(tilt[0]!, tilt[1]!);
    const values: Record<string, number | number[]> = {
      position: [...position], altitude, velocity: [...velocity], speed, vertical_speed: velocity[2], acceleration: [...acceleration], load_factor: force,
      quaternion: tiltQuaternion(tilt[0]!, tilt[1]!), tilt: angle, attitude_error: angle, omega: [-rate[1]!, rate[0]!, 0.02 * Math.sin(t)],
      gimbal: [...gimbal], gimbal_command: command, thrust, mass, cg, inertia: vehicle.inertia.loaded, mach: airspeed / 340, alpha,
      dynamic_pressure: q, axial_force: drag, normal_force: q * vehicle.ref_area * 2 * alpha, cp: vehicle.cp ?? 0, stability: (cg - (vehicle.cp ?? 0)) / vehicle.diameter,
      wind: [...wind], density: rho, pressure: 101325 * Math.exp(-altitude / 8434), nav_attitude_error: 0.004 + 0.002 * Math.abs(noise.normal()), nav_tilt_error: 0.003,
      nav_altitude: altitude + 0.25 * noise.normal(), nav_vertical_speed: velocity[2] + 0.1 * noise.normal(),
    };
    time.push(t);
    for (const [name, v] of Object.entries(values)) rows[name]!.push(...(Array.isArray(v) ? v : [v]));
    maxSpeed = Math.max(maxSpeed, speed);
    maxAcceleration = Math.max(maxAcceleration, Math.hypot(...acceleration));

    for (let i = 0; i < 3; i++) {
      velocity[i]! += acceleration[i]! * DT;
      position[i]! += velocity[i]! * DT;
    }
    if (altitude > 0.01) event("liftoff", t);
    if (altitude > 1.5 && !happened.has("rail_exit")) {
      railSpeed = speed;
      event("rail_exit", t);
    }
    if (t >= MOTOR.burn_time) {
      event("burnout", t);
      if (stopAtBurnout) break;
    }
    if (velocity[2] < 0 && altitude > 5) event("apogee", t);
    const apogee = events.find((e) => e.name === "apogee");
    if (apogee && t > apogee.time + delay && !chute) {
      chute = true;
      event("deploy", t, "Main parachute");
    }
    if (apogee && position[2] <= 0) {
      event("landing", t);
      break;
    }
  }

  const [apogee, opened] = ["apogee", "deploy"].map((name) => events.find((e) => e.name === name));
  const data: MockFlight["data"] = {};
  for (const [name, values] of Object.entries(rows)) {
    if (values.length === 0) continue; // the flight computer here has no states
    const size = values.length / time.length;
    data[name] = [Float32Array.from(values), size === 1 ? [time.length] : [time.length, size]];
  }
  return {
    time: Float64Array.from(time),
    data,
    events,
    summary: {
      apogee: apogee?.altitude ?? Math.max(...rows.altitude!), apogee_time: apogee?.time ?? NaN, max_speed: maxSpeed, max_mach: maxSpeed / 340, max_acceleration: maxAcceleration,
      rail_exit_speed: railSpeed, max_tilt: Math.max(...rows.tilt!.slice(0, Math.ceil(MOTOR.burn_time / DT))), flight_time: time.at(-1)!, landing_speed: Math.abs(velocity[2]), drift: Math.hypot(position[0], position[1]),
      landing_east: position[0], landing_north: position[1], burnout_time: MOTOR.burn_time, deployment_delay: opened && apogee ? opened.time - apogee.time : NaN, deployment_speed: opened?.speed ?? NaN, min_stability: Math.min(...rows.stability!.slice(0, 50)),
    },
    parameters: seed === 0 ? {} : { thrust_scale: scale, wind_offset: [wind[0] - 2.4, wind[1] - 0.8, 0] },
  };
}

/** N rockets under one policy, early in training or late. `skill` goes from 0 to 1. */
export function simulateSnapshot(iteration: number, skill: number, count = 48): { header: Record<string, unknown>; arrays: Record<string, [EmberArray, number[]]> } {
  const steps = 90;
  const dt = 0.05;
  const noise = random(iteration + 7);
  const time = Float32Array.from({ length: steps }, (_, i) => i * dt);
  // Every other rocket joins somewhere in the burn, the same one at the same time in every iteration.
  const chance = random(3);
  const start = Array.from({ length: count }, (_, n) => (n % 2 ? 0 : 0.6 * MOTOR.burn_time * chance.uniform()));
  const clock = Float32Array.from({ length: steps * count }, (_, i) => start[i % count]! + time[Math.floor(i / count)]!);
  const position = new Float32Array(steps * count * 3);
  const quaternion = new Float32Array(steps * count * 4);
  const gimbal = new Float32Array(steps * count * 2);
  const thrust = new Float32Array(steps * count);
  const alive = new Uint8Array(steps * count);
  const tilt = new Float32Array(steps * count);
  const outcome = new Uint8Array(count).fill(1);
  for (let n = 0; n < count; n++) {
    let [a, b] = [0.12 * noise.normal(), 0.12 * noise.normal()];
    let [wa, wb] = [0.2 * noise.normal(), 0.2 * noise.normal()];
    const gain = 9 * skill * (0.7 + 0.6 * noise.uniform()) - 2.2 * (1 - skill);
    const [vx, vy, vz] = [[0], [0], [0]] as [number[], number[], number[]];
    const p = [0, 0, 0];
    let living = 1;
    for (let k = 0; k < steps; k++) {
      const i = k * count + n;
      const burn = thrustAt(clock[i]!, 1);
      if (living && Math.hypot(a, b) > 0.78) {
        living = 0;
        outcome[n] = 0;
      }
      if (clock[i]! > MOTOR.burn_time) living = 0; // held until burnout
      position.set(p, i * 3);
      quaternion.set(tiltQuaternion(a, b), i * 4);
      gimbal.set([Math.max(-0.087, Math.min(0.087, a * skill)), Math.max(-0.087, Math.min(0.087, b * skill))], i * 2);
      thrust[i] = burn;
      alive[i] = living;
      tilt[i] = Math.hypot(a, b);
      if (!living) continue;
      wa += (-gain * a - 3.2 * skill * wa + 0.3 * noise.normal()) * dt;
      wb += (-gain * b - 3.2 * skill * wb + 0.3 * noise.normal()) * dt;
      a += wa * dt;
      b += wb * dt;
      const acceleration = burn / 1.05;
      vx[0]! += acceleration * Math.sin(a) * dt;
      vy[0]! += acceleration * Math.sin(b) * dt;
      vz[0] = Math.max(0, vz[0]! + (acceleration * Math.cos(Math.hypot(a, b)) - G) * dt);
      p[0]! += vx[0]! * dt;
      p[1]! += vy[0]! * dt;
      p[2]! += vz[0]! * dt;
    }
  }
  return {
    header: { iteration, task: "ascent", vehicle: "Atlas", gimbal_limit: 0.087, success_rate: outcome.reduce((s, o) => s + (o === 1 ? 1 : 0), 0) / count },
    arrays: {
      time: [time, [steps]], position: [position, [steps, count, 3]], quaternion: [quaternion, [steps, count, 4]], gimbal: [gimbal, [steps, count, 2]],
      thrust: [thrust, [steps, count]], alive: [alive, [steps, count]], outcome: [outcome, [count]], c_tilt: [tilt, [steps, count]], c_flight_time: [clock, [steps, count]],
    },
  };
}
