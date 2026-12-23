import { Quaternion, Vector3 } from "three";
import { expect, test } from "vitest";
import { bodyToWorld, gimbalRotation, heading, launchAttitude, NOSE, tunnelAttitude, type Quat } from "./frames";

const close = (v: Vector3, x: number, y: number, z: number) => {
  expect(v.x).toBeCloseTo(x, 9);
  expect(v.y).toBeCloseTo(y, 9);
  expect(v.z).toBeCloseTo(z, 9);
};
const rad = Math.PI / 180;

test("azimuth is a compass angle in an east-north-up world", () => {
  close(heading(0), 0, 1, 0);
  close(heading(90), 1, 0, 0);
  close(heading(180), 0, -1, 0);
  close(heading(270), -1, 0, 0);
  close(heading(45, 90), 0, 0, 1);
});

test("a rail at 80 degrees towards the east points the nose there", () => {
  close(NOSE.clone().applyQuaternion(launchAttitude(80, 90)), Math.cos(80 * rad), 0, Math.sin(80 * rad));
  close(NOSE.clone().applyQuaternion(launchAttitude(90, 123)), 0, 0, 1);
});

test("roll on the pad turns body x towards body y", () => {
  close(new Vector3(1, 0, 0).applyQuaternion(launchAttitude(90, 0, 90)), 0, 1, 0);
});

test("a recorded quaternion is scalar-last and turns body into world", () => {
  // Nose tilted 30 degrees towards north: a rotation of -30 degrees about east.
  const q: Quat = [Math.sin(-15 * rad), 0, 0, Math.cos(-15 * rad)];
  close(NOSE.clone().applyQuaternion(new Quaternion(...q)), 0, Math.sin(30 * rad), Math.cos(30 * rad));
});

test("the recorded position is the centre of mass, so the tail hangs below it", () => {
  const upright = { position: [10, 20, 100], quaternion: [0, 0, 0, 1], cg: 0.6 } satisfies Parameters<typeof bodyToWorld>[0];
  close(bodyToWorld(upright, [0, 0, 0]), 10, 20, 99.4);
  close(bodyToWorld(upright, [0.05, 0, 1.16]), 10.05, 20, 100.56);
  const lyingEast = { ...upright, quaternion: [0, Math.SQRT1_2, 0, Math.SQRT1_2] satisfies Quat };
  close(bodyToWorld(lyingEast, [0, 0, 1.6]), 11, 20, 100);
});

test("positive deflection tilts the thrust towards +x and +y, and the nozzle the other way", () => {
  const thrust = NOSE.clone().applyQuaternion(gimbalRotation([5 * rad, 0]));
  close(thrust, Math.sin(5 * rad), 0, Math.cos(5 * rad));
  expect(NOSE.clone().applyQuaternion(gimbalRotation([0, 5 * rad])).y).toBeCloseTo(Math.sin(5 * rad), 9);
  const nozzle = new Vector3(0, 0, -0.1).applyQuaternion(gimbalRotation([5 * rad, 0]));
  expect(nozzle.x).toBeLessThan(0);
  // Torque about the centre of mass above the pivot: r x F has the sign the simulator uses, -y for +dx.
  const torque = new Vector3(0, 0, -0.5).cross(thrust);
  expect(torque.y).toBeLessThan(0);
  expect(new Vector3(0, 0, -0.5).cross(NOSE.clone().applyQuaternion(gimbalRotation([0, 5 * rad]))).x).toBeGreaterThan(0);
});

test("in the wind tunnel the nose points into the wind and the normal force up", () => {
  const [alpha, phi] = [0.2, 0.7];
  const turned = (x: number, y: number, z: number) => new Vector3(x, y, z).applyQuaternion(tunnelAttitude(alpha, phi));
  close(turned(-Math.sin(alpha) * Math.cos(phi), -Math.sin(alpha) * Math.sin(phi), -Math.cos(alpha)), 1, 0, 0); // air relative to the vehicle
  close(turned(0, 0, 1), -Math.cos(alpha), 0, Math.sin(alpha));
  close(turned(-Math.cos(phi), -Math.sin(phi), 0), Math.sin(alpha), 0, Math.cos(alpha)); // where a positive cn pushes
  close(NOSE.clone().applyQuaternion(tunnelAttitude(Math.PI / 2, 0)), 0, 0, 1); // broadside to the wind
});
