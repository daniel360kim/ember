import { Quaternion, Vector3 } from "three";
import { expect, test } from "vitest";
import { bodyToWorld } from "@studio/scene/frames";
import { FAST, type FastColumn } from "../api/types";
import { angleAt, leanToPoint, pointToLean, radiusOf } from "./lean";
import { MOTOR, ROCKET, rocketMesh } from "./mesh";
import { gimbalFromPad, leanOnPad, nozzleOnPad } from "./NozzlePad";
import { depthBelow, rocketPose, thrustOf } from "./pose";

test("the scale of the level gives small angles room, and can be read back", () => {
  expect([0, 5, 15, 45, 90].map(radiusOf)).toEqual([...[0, 5, 15, 45, 90].map(radiusOf)].sort());
  expect(radiusOf(5)).toBeGreaterThan(0.25);
  expect(radiusOf(170)).toBe(1);
  for (const angle of [0.5, 5, 45, 90]) expect(angleAt(radiusOf(angle))).toBeCloseTo(angle);
  const [x, y] = leanToPoint([3, 4]);
  expect(y / x).toBeCloseTo(4 / 3);
  expect(Math.hypot(x, y)).toBeCloseTo(radiusOf(5));
  const back = pointToLean([x, y]);
  expect(back[0]).toBeCloseTo(3);
  expect(back[1]).toBeCloseTo(4);
  expect(leanToPoint([0, 0])).toEqual([0, 0]);
});

test("the end of the nozzle is drawn at [x, -y], with body +Y up", () => {
  // On the screen y grows downwards: a nozzle command +y moves the end towards body -Y, which is down.
  expect(nozzleOnPad([5, 0], 5)).toEqual([1, 0]);
  expect(nozzleOnPad([0, 5], 5)).toEqual([0, 1]);
  // A nose that leans towards +Y is drawn up.
  expect(leanOnPad([0, 5], 5)).toEqual([0, -1]);
  expect(gimbalFromPad(nozzleOnPad([1.5, -2.25], 5), 5)).toEqual([1.5, -2.25]);
  expect(gimbalFromPad([3, -0.002], 5)).toEqual([5, -0.01]);
  expect(Object.is(gimbalFromPad([0, -0.0001], 5)[1], 0)).toBe(true);
});

test("a nozzle that steers right pushes the tail under the nose", () => {
  // The nose leans to +X and +Y. The controller answers with x = -k lean_x, y = +k lean_y (docs/design.md).
  const lean = [10, 6] as const;
  const [thrustX, thrustY] = thrustOf([-0.3 * lean[0], 0.3 * lean[1]]);
  // The thrust acts below the centre of mass, so that it has to point to where the nose leans to turn it back.
  expect(Math.sign(thrustX)).toBe(1);
  expect(Math.sign(thrustY)).toBe(1);
  expect(thrustOf([0, 0])).toEqual([0, 0]);
});

function table(rows: Partial<Record<FastColumn, number>>[]) {
  const columns = Object.fromEntries(FAST.map((name) => [name, rows.map((row) => row[name] ?? (name === "qw" ? 1 : 0))]));
  return { length: rows.length, column: (name: string) => columns[name] ?? null };
}

test("the rocket stands on the ground, and climbs only when it flies", () => {
  const still = rocketPose(table([{ t: 0, altitude: 3 }, { t: 1, altitude: 3 }]), 0.5, "auto")!;
  const foot = still.position[2] - ROCKET.cg + ROCKET.nozzle;
  expect(foot).toBeCloseTo(0);
  expect(still.thrust).toBe(0);

  const boost = table([{ t: 0, altitude: 10, phase: 2, gimbal_x: 1 }, { t: 1, altitude: 10, phase: 2, gimbal_x: 3 }]);
  const flying = rocketPose(boost, 0.5, "auto")!;
  expect(flying.position[2] - still.position[2]).toBeCloseTo(10);
  expect(flying.thrust).toBeGreaterThan(0);
  expect(flying.gimbal![0]).toBeCloseTo((-2 * Math.PI) / 180);
  expect(rocketPose(boost, 0.5, "attitude")!.position[2]).toBeCloseTo(still.position[2]);
});

test("the attitude is that of the board: a quaternion from body to world, scalar last", () => {
  const half = Math.PI / 8;
  const leaning = table([{ t: 0, qx: Math.sin(half), qw: Math.cos(half) }]);
  const pose = rocketPose(leaning, 0, "attitude")!;
  // Turned by 45 degrees about +X, the nose points up and to -Y.
  const nose = bodyToWorld(pose, [0, 0, ROCKET.length]).sub(bodyToWorld(pose, [0, 0, 0]));
  expect(nose.x).toBeCloseTo(0);
  expect(nose.y).toBeCloseTo(-Math.SQRT1_2);
  expect(nose.z).toBeCloseTo(Math.SQRT1_2);
  // The table is only as good as the quaternion three.js makes of it.
  expect(new Vector3(0, 0, 1).applyQuaternion(new Quaternion(...pose.quaternion)).y).toBeCloseTo(-Math.SQRT1_2);
});

test("over a gap the rocket keeps its attitude, and without any there is no picture", () => {
  const gap = { t: 1, qx: NaN, qy: NaN, qz: NaN, qw: NaN, phase: NaN, altitude: NaN, gimbal_x: NaN };
  const pose = rocketPose(table([{ t: 0, qx: 0.6, qw: 0.8 }, gap]), 1, "auto")!;
  expect(pose.quaternion[0]).toBeCloseTo(0.6);
  expect(pose.gimbal!.every(Number.isFinite)).toBe(true);
  expect(rocketPose(table([gap]), 1, "auto")).toBeNull();
  expect(rocketPose(table([]), 0, "auto")).toBeNull();
  expect(rocketPose(table([{ t: 0 }]), NaN, "auto")).toBeNull();
});

test("lying on its side it rests on its radius", () => {
  expect(depthBelow([0, Math.SQRT1_2, 0, Math.SQRT1_2])).toBeCloseTo(ROCKET.radius);
});

test("the rocket is made of closed surfaces that point outwards", () => {
  const mesh = rocketMesh();
  expect(mesh.components.some((c) => c.name === MOTOR)).toBe(true);
  for (const { name, vertices, faces } of mesh.components) {
    expect(Math.max(...faces), name).toBeLessThan(vertices.length / 3);
    let volume = 0;
    const at = (i: number) => new Vector3(vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]);
    for (let f = 0; f < faces.length; f += 3) volume += at(faces[f]!).dot(at(faces[f + 1]!).cross(at(faces[f + 2]!))) / 6;
    expect(volume, name).toBeGreaterThan(0);
  }
});
